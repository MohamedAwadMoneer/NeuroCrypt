import base64
import binascii
import hmac
import os
import hashlib
import io
import json
import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from PIL import Image

# ==========================================
# 🚀 1. استدعاءات كل أعضاء المشروع (1 إلى 7)
# ==========================================
from modules.sensitivity_analyzer.analyzer import MAX_INPUT_CHARS, analyze_sensitivity  # Member 1
from modules.decision_engine.decision import select_security_mode            # Member 2
from modules.hybrid_crypto import hybrid_engine as H                         # Member 3, 4, 5
from modules.hybrid_crypto.keystore import load_or_create_keys               
from modules.hybrid_crypto.wire import package_to_bytes, package_from_bytes
from modules.rsa_crypto.rsa_oaep import generate_rsa_keys, unwrap_secret_rsa, wrap_secret_rsa
from modules.post_quantum.mlkem_768 import benchmark_mlkem
from modules.steganography.lsb_stego import embed_payload, extract_payload, check_image_capacity # Member 6

# 🚨 استدعاء الحارس الذكي الخاص بالعضو رقم 7
from modules.intrusion_detection import ai_guard                             # Member 7

app = FastAPI(title="NeuroCrypt - Enterprise Backend API", version="2.0")
_LOGGER = logging.getLogger(__name__)
DEFAULT_CORS_ORIGINS = "http://127.0.0.1:8000,http://localhost:8000"
CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "NEUROCRYPT_CORS_ORIGINS",
        DEFAULT_CORS_ORIGINS,
    ).split(",")
    if origin.strip()
]
MAX_REQUEST_BODY_BYTES = 12 * 1024 * 1024
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 8_000_000
MAX_PACKAGE_BYTES = 2 * 1024 * 1024

class RequestBodyLimitMiddleware:
    """Buffer and bound request bodies before multipart parsing or route execution."""
    def __init__(self, app, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", ()))
        raw_length = headers.get(b"content-length")
        if raw_length is not None:
            try:
                content_length = int(raw_length)
            except ValueError:
                response = JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)
                await response(scope, receive, send)
                return
            if content_length < 0 or content_length > self.max_bytes:
                response = JSONResponse({"detail": "Request body exceeds the allowed size."}, status_code=413)
                await response(scope, receive, send)
                return

        body = bytearray()
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] == "http.disconnect": return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_bytes:
                response = JSONResponse({"detail": "Request body exceeds the allowed size."}, status_code=413)
                await response(scope, receive, send)
                return
            body.extend(chunk)
            more_body = message.get("more_body", False)

        replayed = False
        async def replay_receive():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)

app.add_middleware(
    RequestBodyLimitMiddleware,
    max_bytes=MAX_REQUEST_BODY_BYTES,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ==========================================
# 🔐 2. إعدادات الأمان وقاعدة البيانات
# ==========================================
DB_FILE = os.environ.get("NEUROCRYPT_DB_FILE", "neurocrypt.db")

# 🚨 توجيه الـ AI Guard (Member 7) لنفس الداتا بيز الخاصة بالسيرفر
ai_guard.set_db_path(DB_FILE)

@contextmanager
def _db_connection():
    connection = sqlite3.connect(DB_FILE)
    try:
        with connection:
            yield connection
    finally:
        connection.close()

MASTER_KEY_ENV = "NEUROCRYPT_MASTER_KEY"
API_TOKENS_ENV = "NEUROCRYPT_API_TOKENS"

# Database key wrapping (v2): scrypt-derived KEK with a persisted salt, and the
# wrapped AES key bound to the package fingerprint and the owning account.
_DB_KEY_V2_PREFIX = "v2:"
_KEK_MIN_DISTINCT_BYTES = 16
_KEK_SALT_BYTES = 16
_KEK_SCRYPT_N = 2 ** 14
_KEK_SCRYPT_R = 8
_KEK_SCRYPT_P = 1
_LEGACY_DB_KEY_AAD = b"neurocrypt_db"


def _kek_salt_path() -> str:
    return f"{DB_FILE}.kek_salt"


def _load_or_create_kek_salt() -> bytes:
    """Return the persisted scrypt salt, creating it once with 0600 permissions."""
    path = _kek_salt_path()
    try:
        salt = Path(path).read_bytes()
        if len(salt) != _KEK_SALT_BYTES:
            raise RuntimeError(f"KEK salt file {path} is malformed.")
        return salt
    except FileNotFoundError:
        pass
    salt = os.urandom(_KEK_SALT_BYTES)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        salt = Path(path).read_bytes()
        if len(salt) != _KEK_SALT_BYTES:
            raise RuntimeError(f"KEK salt file {path} is malformed.") from None
        return salt
    with os.fdopen(fd, "wb") as handle:
        handle.write(salt)
    return salt


def _database_kek() -> bytes:
    master_secret = os.environ.get(MASTER_KEY_ENV)
    if master_secret is None or len(master_secret.encode("utf-8")) < 32:
        raise RuntimeError(f"{MASTER_KEY_ENV} must be configured with at least 32 UTF-8 bytes.")
    secret_bytes = master_secret.encode("utf-8")
    if len(set(secret_bytes)) < _KEK_MIN_DISTINCT_BYTES:
        raise RuntimeError(f"{MASTER_KEY_ENV} must contain at least 16 distinct bytes.")
    salt = _load_or_create_kek_salt()
    return hashlib.scrypt(
        secret_bytes,
        salt=salt,
        n=_KEK_SCRYPT_N,
        r=_KEK_SCRYPT_R,
        p=_KEK_SCRYPT_P,
        dklen=32,
    )

def _configured_api_tokens() -> dict[str, str]:
    raw_tokens = os.environ.get(API_TOKENS_ENV)
    if raw_tokens is None:
        raise HTTPException(status_code=503, detail=f"{API_TOKENS_ENV} is not configured.")
    try: tokens = json.loads(raw_tokens)
    except json.JSONDecodeError: tokens = None
    if (not isinstance(tokens, dict) or not tokens or any(not isinstance(k, str) or not k or len(k) > 128 or not isinstance(v, str) or len(v.encode("utf-8")) < 32 for k, v in tokens.items()) or len(set(tokens.values())) != len(tokens)):
        raise HTTPException(status_code=503, detail=f"{API_TOKENS_ENV} must map unique owner IDs to tokens of at least 32 bytes.")
    return tokens

def _require_api_token(authorization: str | None = Header(default=None)) -> str:
    tokens = _configured_api_tokens()
    scheme, separator, supplied = (authorization or "").partition(" ")
    if not separator or scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Bearer authentication required.", headers={"WWW-Authenticate": "Bearer"})
    supplied_bytes = supplied.encode("utf-8")
    owner_id = next((candidate for candidate, token in tokens.items() if hmac.compare_digest(supplied_bytes, token.encode("utf-8"))), None)
    if owner_id is None:
        raise HTTPException(status_code=401, detail="Bearer authentication required.", headers={"WWW-Authenticate": "Bearer"})
    return owner_id

def _require_admin_token(owner_id: str = Depends(_require_api_token)) -> str:
    if owner_id != "admin": raise HTTPException(status_code=403, detail="Administrator authorization required.")
    return owner_id

def _db_key_aad(package_hash: str, owner_id: str) -> bytes:
    return f"neurocrypt_db:v2:{package_hash}:{owner_id}".encode("utf-8")


def encrypt_db_key(key_bytes: bytes, package_hash: str, owner_id: str) -> str:
    if not key_bytes: return ""
    nonce = os.urandom(12)
    ct = AESGCM(_database_kek()).encrypt(
        nonce, key_bytes, _db_key_aad(package_hash, owner_id)
    )
    return _DB_KEY_V2_PREFIX + base64.b64encode(nonce + ct).decode("utf-8")


def _decrypt_legacy_db_key(enc_str: str) -> bytes | None:
    """Decrypt a v1 row: single SHA-256 of the master key, static AAD."""
    master_secret = os.environ.get(MASTER_KEY_ENV)
    if master_secret is None:
        return None
    try:
        data = base64.b64decode(enc_str, validate=True)
        if len(data) < 28: return None
        legacy_kek = hashlib.sha256(master_secret.encode("utf-8")).digest()
        return AESGCM(legacy_kek).decrypt(data[:12], data[12:], _LEGACY_DB_KEY_AAD)
    except Exception: return None


def decrypt_db_key(enc_str: str, package_hash: str, owner_id: str) -> bytes | None:
    if not enc_str: return None
    if enc_str.startswith(_DB_KEY_V2_PREFIX):
        try:
            data = base64.b64decode(enc_str[len(_DB_KEY_V2_PREFIX):], validate=True)
            if len(data) < 28: return None
            return AESGCM(_database_kek()).decrypt(
                data[:12], data[12:], _db_key_aad(package_hash, owner_id)
            )
        except Exception: return None

    secret = _decrypt_legacy_db_key(enc_str)
    if secret is None: return None
    # One-time migration: replace the v1 row with a v2 wrap bound to this package/owner.
    rewrapped = encrypt_db_key(secret, package_hash, owner_id)
    try:
        with _db_connection() as conn:
            conn.execute(
                "UPDATE encrypted_packages SET aes_key_enc = ? "
                "WHERE sha256 = ? AND owner_id = ? AND aes_key_enc = ?",
                (rewrapped, package_hash, owner_id, enc_str),
            )
    except sqlite3.Error:
        _LOGGER.warning("Legacy AES key rewrap could not be persisted.")
    return secret

def _validate_image_size(image_bytes: bytes) -> None:
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            if image.format not in {"PNG", "BMP"}:
                raise HTTPException(status_code=415, detail="Only PNG and BMP images are supported.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions exceed the allowed pixel count.")
    except HTTPException: raise
    except Exception:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid supported image.") from None

def init_db():
    _LOGGER.info("Initializing SQLite database.")
    # The IDS must share the configured database, not the import-time default.
    ai_guard.set_db_path(DB_FILE)
    with _db_connection() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS encrypted_packages (sha256 TEXT PRIMARY KEY, aes_key_enc TEXT, mode TEXT, owner_id TEXT, created_at DATETIME DEFAULT CURRENT_TIMESTAMP)")
        if "owner_id" not in {row[1] for row in conn.execute("PRAGMA table_info(encrypted_packages)")}:
            conn.execute("ALTER TABLE encrypted_packages ADD COLUMN owner_id TEXT")
init_db()

_LOGGER.info("Loading persistent RSA and ML-KEM keys.")
KEYS = load_or_create_keys(os.environ.get("NEUROCRYPT_KEYS_DIR", "keys"))
_LOGGER.info("Server startup initialization complete.")

# ==========================================
# 📊 Measured cryptography benchmarks (admin only, cached)
# ==========================================
_BENCHMARK_ITERATIONS = 5
BENCHMARK_CACHE_SECONDS = 300
_BENCHMARK_CACHE: tuple[float, dict] | None = None
_benchmark_lock = threading.Lock()


def _benchmark_now() -> float:
    return time.time()


def _benchmark_rsa(iterations: int = _BENCHMARK_ITERATIONS) -> dict[str, float]:
    """Mean RSA-2048 timings (ms) for key generation, OAEP wrap and OAEP unwrap."""
    public_pem, private_pem = generate_rsa_keys()
    secret = os.urandom(32)
    wrapped = wrap_secret_rsa(secret, public_pem)
    jobs = (
        ("keygen_ms", generate_rsa_keys),
        ("wrap_ms", lambda: wrap_secret_rsa(secret, public_pem)),
        ("unwrap_ms", lambda: unwrap_secret_rsa(wrapped, private_pem)),
    )
    results: dict[str, float] = {}
    for name, job in jobs:
        start = time.perf_counter()
        for _ in range(iterations):
            job()
        results[name] = (time.perf_counter() - start) * 1000 / iterations
    return results


@app.get("/api/benchmark")
def get_crypto_benchmark(_: str = Depends(_require_admin_token)) -> dict:
    global _BENCHMARK_CACHE
    now = _benchmark_now()
    with _benchmark_lock:
        if _BENCHMARK_CACHE is not None and now < _BENCHMARK_CACHE[0]:
            return _BENCHMARK_CACHE[1]
        rsa_results = _benchmark_rsa(_BENCHMARK_ITERATIONS)
        mlkem_results = benchmark_mlkem(_BENCHMARK_ITERATIONS)
        payload = {
            "rsa": {
                "keygen_ms": rsa_results["keygen_ms"],
                "wrap_ms": rsa_results["wrap_ms"],
                "unwrap_ms": rsa_results["unwrap_ms"],
            },
            "mlkem": {
                "keygen_ms": mlkem_results["KeyGen"],
                "encapsulate_ms": mlkem_results["Encap"],
                "decapsulate_ms": mlkem_results["Decap"],
            },
        }
        _BENCHMARK_CACHE = (now + BENCHMARK_CACHE_SECONDS, payload)
        return payload


# Only the pinned vendor assets are exposed; the rest of the tree stays private.
_VENDOR_DIR = Path(__file__).resolve().parent / "static" / "vendor"
_VENDOR_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static/vendor", StaticFiles(directory=str(_VENDOR_DIR)), name="vendor")


# ==========================================
# 🧠 3. مسارات الـ API (Encryption Pipeline)
# ==========================================
@app.post("/api/encrypt")
async def process_encrypt(
    request: Request,
    text: str = Form(...),
    cover_image: UploadFile | None = File(default=None),
    owner_id: str = Depends(_require_api_token),
):
    client_ip = request.client.host if request.client else "unknown"
    
    # 🚨 Step 0: Check IDS Block Status (Member 7)
    guard = ai_guard.is_blocked(client_ip)
    if guard["blocked"]:
        raise HTTPException(status_code=429, detail=f"IP Blocked: {guard['reason']}")

    try:
        if len(text) > MAX_INPUT_CHARS: raise HTTPException(status_code=413, detail=f"Text exceeds {MAX_INPUT_CHARS} chars.")

        img_bytes = None
        if cover_image and cover_image.filename:
            img_bytes = await cover_image.read(MAX_IMAGE_BYTES + 1)
            if len(img_bytes) > MAX_IMAGE_BYTES: raise HTTPException(status_code=413, detail="Cover image too large.")
            _validate_image_size(img_bytes)

        analysis = analyze_sensitivity(text)
        decision = select_security_mode(analysis)
        mode = decision.get("security_mode")
        if mode not in {"AES_ONLY", "RSA_HYBRID", "PQC_HYBRID"}:
            mode, decision["is_fallback"] = "PQC_HYBRID", True
        
        sym_key = os.urandom(32) if mode == "AES_ONLY" else None
        if sym_key is not None:
            try: _database_kek()
            except RuntimeError: raise HTTPException(status_code=503, detail="Master key missing.") from None
            
        pkg_dict = H.hybrid_encrypt(text.encode("utf-8"), mode, rsa_pub=KEYS["rsa_pub"], mlkem_pub=KEYS["mlkem_pub"], symmetric_key=sym_key)
        package_bytes = package_to_bytes(pkg_dict)
        
        stego_img_b64, stego_psnr = None, 0
        if img_bytes is not None:
            try: cap = check_image_capacity(img_bytes, len(package_bytes))
            except Exception: raise HTTPException(status_code=400, detail="Invalid cover image.") from None
            if not cap["fits"]: raise HTTPException(status_code=422, detail="Cover image too small.")
            try: stego_result = embed_payload(img_bytes, package_bytes)
            except Exception: raise HTTPException(status_code=400, detail="Stego embed failed.") from None
            sha256_hash = stego_result["sha256"]
            stego_img_b64 = base64.b64encode(stego_result["stego_png_bytes"]).decode("utf-8")
            stego_psnr = round(stego_result["psnr"], 2)
        else:
            sha256_hash = hashlib.sha256(package_bytes).hexdigest()
            
        with _db_connection() as conn:
            conn.execute("INSERT OR REPLACE INTO encrypted_packages (sha256, aes_key_enc, mode, owner_id) VALUES (?, ?, ?, ?)", (sha256_hash, encrypt_db_key(sym_key, sha256_hash, owner_id), mode, owner_id))
            
        # 🚨 Log Success to AI Guard
        ai_guard.check_and_log_event(client_ip, "/api/encrypt", True, "ENCRYPT")
        
        return {
            "success": True, "analysis": analysis, "decision": decision, 
            "crypto_size": len(package_bytes), "package_b64": base64.b64encode(package_bytes).decode("utf-8"),
            "stego": {"image_b64": stego_img_b64, "psnr": stego_psnr, "sha256": sha256_hash}
        }
    except HTTPException:
        raise
    except Exception as exc:
        # 🚨 Log Failure to AI Guard
        ai_guard.check_and_log_event(client_ip, "/api/encrypt", False, "ENCRYPT")
        _LOGGER.error("Encryption pipeline failed (%s).", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Encryption pipeline failed.") from None

@app.post("/api/decrypt")
async def process_decrypt(
    request: Request,
    payload_b64: str = Form(""),
    stego_image: UploadFile | None = File(default=None),
    owner_id: str = Depends(_require_api_token),
):
    client_ip = request.client.host if request.client else "unknown"
    
    # 🚨 Step 0: Check IDS Block Status
    guard = ai_guard.is_blocked(client_ip)
    if guard["blocked"]:
        raise HTTPException(status_code=429, detail=f"IP Blocked: {guard['reason']}")

    try:
        has_image = bool(stego_image and stego_image.filename)
        has_payload = bool(payload_b64.strip())
        if has_image == has_payload:
            raise HTTPException(status_code=400, detail="Provide exactly one of payload_b64 or stego_image.")

        if has_image:
            img_bytes = await stego_image.read(MAX_IMAGE_BYTES + 1)
            if len(img_bytes) > MAX_IMAGE_BYTES: raise HTTPException(status_code=413, detail="Stego image too large.")
            _validate_image_size(img_bytes)
            try: extract_result = extract_payload(img_bytes)
            except Exception: raise HTTPException(status_code=400, detail="Stego extraction failed.") from None
            if not extract_result["integrity_valid"]:
                # 🚨 Log Tampering to AI Guard (Failed Checksum)
                ai_guard.check_and_log_event(client_ip, "/api/decrypt", False, "TAMPER")
                raise HTTPException(status_code=400, detail="Stego image integrity validation failed.")
            package_bytes, sha256_hash = extract_result["payload"], extract_result["sha256"]
        else:
            try: package_bytes = base64.b64decode(payload_b64, validate=True)
            except Exception: raise HTTPException(status_code=400, detail="Invalid Base64.") from None
            sha256_hash = hashlib.sha256(package_bytes).hexdigest()

        if len(package_bytes) > MAX_PACKAGE_BYTES: raise HTTPException(status_code=413, detail="Package too large.")
        
        with _db_connection() as conn:
            row = conn.execute("SELECT aes_key_enc, mode FROM encrypted_packages WHERE sha256 = ? AND owner_id = ?", (sha256_hash, owner_id)).fetchone()
            
        if not row:
            ai_guard.check_and_log_event(client_ip, "/api/decrypt", False, "DECRYPT")
            raise HTTPException(status_code=404, detail="Package fingerprint not found.")
            
        expected_mode = row[1]
        aes_key = decrypt_db_key(row[0], sha256_hash, owner_id)
        if expected_mode == "AES_ONLY" and aes_key is None:
            raise HTTPException(status_code=503, detail="Stored AES key unavailable.")
        
        plaintext = H.hybrid_decrypt(package_from_bytes(package_bytes), rsa_priv=KEYS["rsa_priv"], mlkem_priv=KEYS["mlkem_priv"], symmetric_key=aes_key, expected_mode=expected_mode)
        
        # 🚨 Evaluate Security via AI Guard
        res = ai_guard.check_and_log_event(client_ip, "/api/decrypt", True, "DECRYPT")
        return {"success": True, "plaintext": plaintext.decode("utf-8"), "ids_status": res["status"], "ids_msg": res["alert_message"]}
        
    except HTTPException:
        raise
    except H.HybridCryptoError:
        # 🚨 Log Tampering/Wrong Key to AI Guard
        res = ai_guard.check_and_log_event(client_ip, "/api/decrypt", False, "TAMPER")
        raise HTTPException(status_code=400, detail=res["alert_message"] if res["status"] != "SAFE" else "Decryption failed: tampered payload.") from None
    except Exception as exc:
        ai_guard.check_and_log_event(client_ip, "/api/decrypt", False, "DECRYPT")
        _LOGGER.error("Decryption pipeline failed (%s).", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Unexpected error.") from None

@app.get("/api/security/events")
def get_security_events(_: str = Depends(_require_admin_token)):
    # 🚨 Fetch logs via Member 7's AI Guard module
    return ai_guard.get_recent_events(limit=15)

@app.post("/api/security/simulate-attack")
def simulate_attack(request: Request, _: str = Depends(_require_admin_token)):
    ip = request.client.host if request.client else "unknown"
    # 🚨 Simulate 6 rapid failed tampering attempts to trigger AI Guard Block
    for _ in range(6): ai_guard.check_and_log_event(ip, "/api/simulate", False, "TAMPER")
    return {"status": "Simulated brute-force attack logged! IP Blocked by AI Guard."}

# ==========================================
# 🖥️ 4. واجهة المستخدم (Dashboard)
# ==========================================
@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    return """
    <!DOCTYPE html>
    <html lang="en" dir="ltr" class="scroll-smooth">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>NeuroCrypt | AI-Driven Hybrid Cryptography</title>
        <script src="/static/vendor/tailwindcss-3.4.17.js" integrity="sha384-igm5BeiBt36UU4gqwWS7imYmelpTsZlQ45FZf+XBn9MuJbn4nQr7yx1yFydocC/K" crossorigin="anonymous"></script>
        <script>
            tailwind.config = { darkMode: 'class', theme: { extend: { fontFamily: { sans: ['Inter'], mono: ['JetBrains Mono'] }, colors: { cyber: { 900: '#06101e', 800: '#0b1d36', 700: '#112b4e', primary: '#00f0ff', secondary: '#ff003c', accent: '#00ff66' } }, boxShadow: { 'neon-cyan': '0 0 15px rgba(0, 240, 255, 0.3)', 'neon-red': '0 0 15px rgba(255, 0, 60, 0.3)', 'neon-green': '0 0 15px rgba(0, 255, 102, 0.3)' } } } }
        </script>
        <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js" integrity="sha384-vsrfeLOOY6KuIYKDlmVH5UiBmgIdB1oEf7p01YgWHuqmOHfZr374+odEv96n9tNC" crossorigin="anonymous"></script>
        <style>
            body { background-color: #030811; background-image: radial-gradient(at 100% 0%, rgba(11, 29, 54, 1) 0px, transparent 50%), radial-gradient(at 0% 100%, rgba(0, 240, 255, 0.05) 0px, transparent 50%); background-attachment: fixed; color: #e2e8f0; }
            .glass-panel { background: rgba(11, 29, 54, 0.6); backdrop-filter: blur(12px); border: 1px solid rgba(0, 240, 255, 0.1); }
            ::-webkit-scrollbar { width: 6px; } ::-webkit-scrollbar-track { background: #030811; } ::-webkit-scrollbar-thumb { background: #112b4e; border-radius: 4px; }
            .loader { border: 3px solid rgba(0, 240, 255, 0.1); border-top-color: #00f0ff; border-radius: 50%; width: 24px; height: 24px; animation: spin 1s linear infinite; }
            @keyframes spin { to { transform: rotate(360deg); } }
            .tab-content { display: none; } .tab-content.active { display: block; }
        </style>
    </head>
    <body class="antialiased min-h-screen flex flex-col selection:bg-cyber-primary selection:text-cyber-900">
        <nav class="glass-panel sticky top-0 z-50 border-b border-cyber-700/50 shadow-neon-cyan">
            <div class="max-w-7xl mx-auto px-4 h-16 flex items-center justify-between">
                <div class="flex items-center gap-3">
                    <div class="w-10 h-10 rounded-lg bg-cyber-800 border border-cyber-primary/30 flex items-center justify-center"><h1 class="text-xl font-black text-cyber-primary">NC</h1></div>
                    <div><h1 class="text-xl font-black text-white">Neuro<span class="text-cyber-primary">Crypt</span></h1></div>
                </div>
                <div class="hidden md:flex space-x-1">
                    <button onclick="switchTab('encrypt')" id="nav-encrypt" class="nav-btn px-4 py-2 rounded-lg text-sm font-bold bg-cyber-primary/10 text-cyber-primary border border-cyber-primary/30 shadow-neon-cyan">Encrypt & Analyze</button>
                    <button onclick="switchTab('decrypt')" id="nav-decrypt" class="nav-btn px-4 py-2 rounded-lg text-sm font-bold text-slate-400 hover:text-white hover:bg-cyber-800 transition-all">Decrypt</button>
                    <button onclick="switchTab('ids')" id="nav-ids" class="nav-btn px-4 py-2 rounded-lg text-sm font-bold text-slate-400 hover:text-white hover:bg-cyber-800 transition-all">IDS Monitor</button>
                    <button onclick="switchTab('benchmarks')" id="nav-benchmarks" class="nav-btn px-4 py-2 rounded-lg text-sm font-bold text-slate-400 hover:text-white hover:bg-cyber-800 transition-all">Benchmarks</button>
                </div>
                <div class="px-3 py-1.5 rounded-full bg-cyber-accent/10 border border-cyber-accent/30 text-cyber-accent text-xs font-bold shadow-neon-green">Fail-Closed Active</div>
            </div>
        </nav>

        <main class="flex-1 max-w-7xl mx-auto w-full px-4 py-8">
            <div class="glass-panel rounded-xl p-4 mb-6">
                <label for="api-token" class="block text-xs font-bold text-cyber-primary mb-2">API Access Token</label>
                <input id="api-token" type="password" autocomplete="off"
                       class="w-full bg-cyber-900/80 border border-cyber-700 rounded-lg p-3 text-sm font-mono"
                       placeholder="Enter the server-configured API token">
            </div>
            <!-- TAB 1: ENCRYPT -->
            <section id="tab-encrypt" class="tab-content active animate-[fadeIn_0.3s_ease-out]">
                <div class="grid grid-cols-1 lg:grid-cols-2 gap-8">
                    <div class="glass-panel rounded-2xl p-6 flex flex-col gap-5">
                        <h2 class="text-xl font-bold text-white mb-1">Data Input</h2>
                        <div class="flex-1"><textarea id="encrypt-input" class="w-full h-32 bg-cyber-900/80 border border-cyber-700 rounded-xl p-4 text-sm font-mono focus:border-cyber-primary outline-none" placeholder="Enter your secret data here..."></textarea></div>
                        <div>
                            <label class="text-xs font-bold text-cyber-primary">Cover Image (Optional - Steganography)</label>
                            <input type="file" id="enc-image" accept=".png,.bmp" class="block w-full text-sm text-slate-400 file:bg-cyber-800 file:text-cyber-primary cursor-pointer border border-cyber-700 rounded-xl bg-cyber-900/50 mt-1" />
                        </div>
                        <button onclick="runEncryption()" id="btn-encrypt" class="w-full py-3.5 bg-gradient-to-r from-cyber-700 to-cyber-800 hover:from-cyber-primary/80 text-white font-bold rounded-xl border border-cyber-primary/50 shadow-neon-cyan transition-all">Analyze & Encrypt</button>
                    </div>

                    <div class="flex flex-col gap-6">
                        <div id="ai-result-card" class="glass-panel rounded-2xl p-6 relative overflow-hidden opacity-50 transition-opacity">
                            <div class="absolute top-0 left-0 w-1 bg-cyber-700 h-full" id="ai-severity-bar"></div>
                            <h3 class="text-sm font-bold text-slate-300 mb-4 pl-2">Sensitivity Analyzer Result</h3>
                            <div class="grid grid-cols-2 gap-4 mb-4">
                                <div class="bg-cyber-900/80 border border-cyber-700 rounded-xl p-3"><div class="text-[10px] text-slate-500 uppercase">Actual Level</div><div id="res-level" class="text-xl font-black text-slate-600">-</div></div>
                                <div class="bg-cyber-900/80 border border-cyber-700 rounded-xl p-3"><div class="text-[10px] text-slate-500 uppercase">Decision Engine</div><div id="res-mode" class="text-sm font-bold text-slate-600 font-mono mt-1">-</div></div>
                            </div>
                            <div class="bg-cyber-900/50 rounded-lg p-3 border border-cyber-800">
                                <p id="res-reason" class="text-xs text-slate-400">Awaiting input...</p>
                                <a id="res-download" class="hidden mt-2 block text-center py-1.5 bg-cyber-primary/20 text-cyber-primary border border-cyber-primary/50 rounded font-bold text-xs cursor-pointer">Download Stego Image</a>
                            </div>
                        </div>
                        <div class="glass-panel rounded-2xl p-6 flex-1 flex flex-col">
                            <h3 class="text-sm font-bold text-slate-300 mb-3">Encrypted Payload (Base64)</h3>
                            <textarea id="res-ciphertext" readonly class="w-full flex-1 bg-cyber-900/80 border border-cyber-700 rounded-xl p-4 text-xs font-mono outline-none" placeholder="Encrypted data will appear here..."></textarea>
                        </div>
                    </div>
                </div>
            </section>

           <!-- TAB 2: DECRYPT -->
            <section id="tab-decrypt" class="tab-content hidden">
                 <div class="max-w-3xl mx-auto glass-panel rounded-3xl p-8 flex flex-col gap-6">
                    <h2 class="text-2xl font-black text-white text-center">Recover & Decrypt (AI Protected)</h2>
                    
                    <div class="relative">
                        <label class="text-xs font-bold text-cyber-primary">Payload (Base64) - Only if no image was used</label>
                        <textarea id="dec-text-input" class="w-full h-24 bg-cyber-900/80 border border-cyber-700 rounded-xl p-4 text-sm font-mono focus:border-cyber-primary outline-none mt-1" placeholder="Paste Base64 payload here..."></textarea>
                        <!-- زرار مسح النص -->
                        <button onclick="document.getElementById('dec-text-input').value=''; document.getElementById('dec-error').classList.add('hidden'); document.getElementById('dec-success').classList.add('hidden');" class="absolute right-2 top-8 text-slate-500 hover:text-cyber-secondary p-1 transition-colors" title="Clear Text">
                            <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"></path></svg>
                        </button>
                    </div>
                    <div class="text-center text-xs font-bold text-slate-500">OR</div>
                    <div>
                        <label class="text-xs font-bold text-cyber-primary">Extract from Stego Image</label>
                        <div class="flex items-center gap-2 mt-1">
                            <input type="file" id="dec-image" accept=".png,.bmp" class="block w-full text-sm file:bg-cyber-800 file:text-cyber-primary border border-cyber-700 rounded-xl bg-cyber-900/50" />
                            <!-- زرار مسح الصورة -->
                            <button onclick="document.getElementById('dec-image').value=''; document.getElementById('dec-error').classList.add('hidden'); document.getElementById('dec-success').classList.add('hidden');" class="text-slate-500 hover:text-cyber-secondary p-2 bg-cyber-900/50 border border-cyber-700 rounded-xl transition-colors" title="Clear Image">
                                <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"></path></svg>
                            </button>
                        </div>
                    </div>

                    <button onclick="runDecryption()" id="btn-decrypt" class="w-full py-3.5 bg-cyber-800 hover:bg-cyber-700 text-white font-bold rounded-xl border border-cyber-600 transition-all">Verify & Decrypt</button>
                    <div id="dec-error" class="hidden mt-2 p-4 bg-red-900/50 border border-red-500 text-red-200 rounded-lg text-center shadow-neon-red"></div>
                    <div id="dec-success" class="hidden mt-2 p-6 bg-cyber-900/50 border border-cyber-accent/50 rounded-lg shadow-neon-green">
                        <h3 class="text-cyber-accent font-bold mb-2">✅ Decrypted Plaintext:</h3>
                        <div id="dec-text" class="text-sm text-white bg-black p-4 rounded border border-cyber-800 font-mono"></div>
                    </div>
                 </div>
            </section>

            <!-- TAB 3: IDS -->
            <section id="tab-ids" class="tab-content hidden">
                <div class="glass-panel rounded-3xl overflow-hidden">
                    <div class="px-6 py-4 border-b border-cyber-700 bg-cyber-900/50 flex justify-between items-center">
                        <h3 class="font-bold text-white">AI Guard - Security Events</h3>
                        <button onclick="simulateAttack()" class="text-xs bg-cyber-secondary/20 text-cyber-secondary border border-cyber-secondary/30 px-3 py-1.5 rounded hover:bg-cyber-secondary/40 transition">Simulate Brute-Force</button>
                    </div>
                    <div class="overflow-x-auto">
                        <table class="w-full text-left text-sm"><tbody id="ids-table-body" class="divide-y divide-cyber-800 text-slate-300 font-mono"></tbody></table>
                    </div>
                </div>
            </section>

            <!-- TAB 4: BENCHMARKS -->
            <section id="tab-benchmarks" class="tab-content hidden">
                <div class="glass-panel rounded-3xl p-8 flex flex-col items-center">
                    <h2 class="text-2xl font-black text-white mb-2">Measured Cryptography Benchmarks (RSA-2048 vs ML-KEM-768)</h2>
                    <p class="text-xs text-slate-400">Live server measurements, cached for five minutes. RSA keygen is shown against ML-KEM keygen; the AEAD step is not part of this chart.</p>
                    <div class="w-full max-w-4xl bg-cyber-900/50 border border-cyber-700 rounded-2xl p-4 mt-6">
                        <canvas id="benchmarkChart" height="100"></canvas>
                    </div>
                </div>
            </section>
        </main>

        <div id="toast-box" class="fixed bottom-5 right-5 z-50 flex flex-col gap-2"></div>

        <script>
            function switchTab(tabId) {
                document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
                document.querySelectorAll('.nav-btn').forEach(btn => btn.className = 'nav-btn px-4 py-2 rounded-lg text-sm font-bold text-slate-400 hover:text-white hover:bg-cyber-800 transition-all');
                document.getElementById(`tab-${tabId}`).classList.add('active');
                document.getElementById(`nav-${tabId}`).className = 'nav-btn px-4 py-2 rounded-lg text-sm font-bold bg-cyber-primary/10 text-cyber-primary border border-cyber-primary/30 shadow-neon-cyan';
                if(tabId === 'ids') fetchSecurityEvents();
                if(tabId === 'benchmarks') initChart();
            }

            function showToast(msg, type='success') {
                const box = document.getElementById('toast-box'), t = document.createElement('div');
                t.className = `px-4 py-3 rounded-lg shadow-lg text-sm font-bold transform transition-all duration-300 translate-y-10 opacity-0 flex items-center gap-2 ${type==='success'?'bg-cyber-accent text-cyber-900':'bg-cyber-secondary text-white'}`;
                t.innerHTML = `<svg class="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>`;
                const label = document.createElement('span');
                label.textContent = msg;
                t.appendChild(label);
                box.appendChild(t); 
                requestAnimationFrame(() => t.classList.remove('translate-y-10', 'opacity-0'));
                setTimeout(() => { t.classList.add('opacity-0', 'scale-95'); setTimeout(() => t.remove(), 300); }, 3000);
            }

            function authorizationHeaders() {
                const token = document.getElementById('api-token').value;
                if (!token) {
                    showToast('Enter the API access token first.', 'error');
                    return null;
                }
                return { 'Authorization': `Bearer ${token}` };
            }

            async function runEncryption() {
                const text = document.getElementById('encrypt-input').value;
                const file = document.getElementById('enc-image').files[0];
                if (!text) return showToast('Enter text payload first!', 'error');
                const headers = authorizationHeaders();
                if (!headers) return;

                const btn = document.getElementById('btn-encrypt');
                const oldHtml = btn.innerHTML;
                btn.innerHTML = `<div class="loader"></div> <span class="ml-2">Processing...</span>`;
                btn.disabled = true;

                const fd = new FormData(); fd.append('text', text);
                if (file) fd.append('cover_image', file);

                try {
                    const res = await fetch('/api/encrypt', { method: 'POST', headers, body: fd });
                    const data = await res.json();
                    if (!res.ok || data.error) {
                        if (res.status === 429) showToast('IP Blocked by AI Guard!', 'error');
                        else showToast(data.detail || data.error || 'Encryption failed.', 'error');
                    } else {
                        let cClass = data.analysis.sensitivity_level === 'HIGH' ? 'text-cyber-secondary' : (data.analysis.sensitivity_level === 'MEDIUM' ? 'text-amber-500' : 'text-cyber-accent');
                        document.getElementById('res-level').innerText = data.analysis.sensitivity_level;
                        document.getElementById('res-level').className = `text-xl font-black ${cClass}`;
                        document.getElementById('res-mode').innerText = data.decision.security_mode;
                        document.getElementById('res-reason').innerText = `Size: ${data.crypto_size} B | Stego: ${file ? 'Yes (PSNR: ' + data.stego.psnr + 'dB)' : 'No'}`;
                        document.getElementById('res-ciphertext').value = data.package_b64;
                        
                        document.getElementById('ai-severity-bar').className = `absolute top-0 left-0 w-1 h-full ${data.analysis.sensitivity_level === 'HIGH' ? 'bg-cyber-secondary shadow-neon-red' : (data.analysis.sensitivity_level === 'MEDIUM' ? 'bg-amber-500' : 'bg-cyber-accent shadow-neon-green')}`;
                        document.getElementById('ai-result-card').classList.remove('opacity-50');
                        
                        if (file) {
                            const dl = document.getElementById('res-download');
                            dl.href = "data:image/png;base64," + data.stego.image_b64; dl.download = "neurocrypt_secret.png"; dl.classList.remove('hidden');
                        } else document.getElementById('res-download').classList.add('hidden');
                        showToast('Encrypted successfully!', 'success');
                    }
                } catch(e) { showToast('Connection Error', 'error'); }
                
                btn.innerHTML = oldHtml; btn.disabled = false;
            }

            async function runDecryption() {
                const file = document.getElementById('dec-image').files[0];
                const b64 = document.getElementById('dec-text-input').value.trim();
                if (!file && !b64) return showToast('Provide image or text payload!', 'error');
                const headers = authorizationHeaders();
                if (!headers) return;
                
                const errBox = document.getElementById('dec-error'), succBox = document.getElementById('dec-success');
                errBox.classList.add('hidden'); succBox.classList.add('hidden');
                
                const btn = document.getElementById('btn-decrypt');
                const oldHtml = btn.innerHTML;
                btn.innerHTML = `<div class="loader"></div>`;
                btn.disabled = true;
                
                const fd = new FormData();
                if (file) fd.append('stego_image', file);
                if (b64) fd.append('payload_b64', b64);

                try {
                    const res = await fetch('/api/decrypt', { method: 'POST', headers, body: fd });
                    if (res.status === 429) { errBox.innerText = '🚨 IP BLOCKED by AI Guard!'; errBox.classList.remove('hidden'); }
                    else {
                        const data = await res.json();
                        if (!res.ok || data.error) { errBox.innerText = data.detail || data.error || 'Decryption failed.'; errBox.classList.remove('hidden'); }
                        else { document.getElementById('dec-text').innerText = data.plaintext; succBox.classList.remove('hidden'); showToast('Decrypted!', 'success'); }
                    }
                } catch(e) { errBox.innerText = 'Connection Error'; errBox.classList.remove('hidden'); }
                
                btn.innerHTML = oldHtml; btn.disabled = false;
            }

            async function fetchSecurityEvents() {
                const headers = authorizationHeaders();
                if (!headers) return;
                const res = await fetch('/api/security/events', { headers });
                if (!res.ok) return showToast('Could not load security events.', 'error');
                const evs = await res.json();
                const tbody = document.getElementById('ids-table-body');
                tbody.replaceChildren();
                evs.forEach(e => {
                    const row = document.createElement('tr');
                    row.className = 'hover:bg-cyber-800/30 transition';

                    const timeCell = document.createElement('td');
                    timeCell.className = 'px-6 py-4';
                    timeCell.textContent = e.created_at;

                    const threatCell = document.createElement('td');
                    const threatClass = e.threat_level === 'Critical' ? 'text-cyber-secondary' : (e.threat_level === 'Medium' ? 'text-amber-500' : 'text-cyber-primary');
                    threatCell.className = `px-6 py-4 font-bold ${threatClass}`;
                    threatCell.textContent = e.threat_level;

                    const typeCell = document.createElement('td');
                    typeCell.className = 'px-6 py-4';
                    typeCell.textContent = e.event_type;

                    const outcomeCell = document.createElement('td');
                    outcomeCell.className = 'px-6 py-4';
                    const badge = document.createElement('span');
                    badge.className = `px-2 py-0.5 rounded border border-current ${e.success ? 'text-cyber-accent bg-cyber-accent/10' : 'text-cyber-secondary bg-cyber-secondary/10'}`;
                    badge.textContent = e.success ? 'ALLOW' : 'BLOCK';
                    outcomeCell.appendChild(badge);

                    row.append(timeCell, threatCell, typeCell, outcomeCell);
                    tbody.appendChild(row);
                });
            }
            async function simulateAttack() {
                const headers = authorizationHeaders();
                if (!headers) return;
                const res = await fetch('/api/security/simulate-attack', {method: 'POST', headers});
                if (!res.ok) return showToast('Could not simulate attack.', 'error');
                showToast('Attack Simulated!', 'error');
                fetchSecurityEvents();
            }
            
            let chartInst = null;
            async function initChart() {
                if (chartInst) return;
                const headers = authorizationHeaders();
                if (!headers) return;
                let metrics;
                try {
                    const res = await fetch('/api/benchmark', { headers });
                    if (!res.ok) return showToast('Could not load measured benchmarks.', 'error');
                    metrics = await res.json();
                } catch (e) { return showToast('Could not load measured benchmarks.', 'error'); }

                Chart.defaults.color = '#94a3b8';
                chartInst = new Chart(document.getElementById('benchmarkChart'), {
                    type: 'bar',
                    data: {
                        labels: ['KeyGen (ms)', 'Encapsulate / Wrap (ms)', 'Decapsulate / Unwrap (ms)'],
                        datasets: [
                            { label: 'RSA-2048 (Classical)', data: [metrics.rsa.keygen_ms, metrics.rsa.wrap_ms, metrics.rsa.unwrap_ms], backgroundColor: 'rgba(245,158,11,0.7)', borderColor: '#f59e0b', borderWidth: 1 },
                            { label: 'ML-KEM-768 (PQC)', data: [metrics.mlkem.keygen_ms, metrics.mlkem.encapsulate_ms, metrics.mlkem.decapsulate_ms], backgroundColor: 'rgba(0,240,255,0.7)', borderColor: '#00f0ff', borderWidth: 1 }
                        ]
                    },
                    options: { responsive: true, scales: { y: { type: 'logarithmic' } } }
                });
            }
        </script>
    </body>
    </html>
    """

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "server:app",
        host=os.environ.get("NEUROCRYPT_HOST", "127.0.0.1"),
        port=int(os.environ.get("NEUROCRYPT_PORT", "8000")),
        reload=False,
    )