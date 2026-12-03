"""
modules/hybrid_crypto/hybrid_engine.py
======================================
Member 4 - Hybrid Orchestrator (RSA + ML-KEM + AES, combined through HKDF-SHA256)

This is the layer the Backend (Member 8) calls directly. Bulk data is protected with
AES-256-GCM (Member 3) and the AES key is delivered through one of three modes:

    AES_ONLY    symmetric only; the 32-byte key is supplied by the caller (``symmetric_key``)
    RSA_HYBRID  random secret S_RSA wrapped with RSA-2048/OAEP (Member 4)
    PQC_HYBRID  S_RSA (RSA-OAEP) combined with S_KEM (ML-KEM-768, Member 5)

Key schedule (as defined in the team guide - never a bare concatenation or XOR):

    K_AES (32B) = HKDF-SHA256( IKM  = S_RSA (32B) || S_KEM (32B),
                               salt = hkdf_salt (16B, random per message),
                               info = b"NeuroCrypt-v1|<MODE>" )

Security properties
-------------------
* Fail-closed: if ANY secret cannot be recovered or the GCM tag does not verify, an
  exception is raised and no plaintext is returned. There is no fallback to a weaker mode.
* ``context_info`` is both the HKDF ``info`` and the AES-GCM associated data (AAD), so
  changing it in a package makes decryption fail.
* Decryption failures use one generic message, so they do not reveal which step failed.
* ``hybrid_decrypt(..., expected_mode=...)`` lets the backend enforce a policy such as
  "accept PQC_HYBRID only" (anyone holding a public key can create an RSA_HYBRID package).

Public API
----------
    derive_hybrid_key(rsa_secret, mlkem_secret, salt, info)               -> 32-byte key
    hybrid_encrypt(plaintext, mode, rsa_pub=None, mlkem_pub=None, *,
                   symmetric_key=None)                                    -> package (dict)
    hybrid_decrypt(package, rsa_priv=None, mlkem_priv=None, *,
                   expected_mode, symmetric_key=None)                     -> plaintext (bytes)
    configure_backends(...)                                               -> None

Package (a dict of raw ``bytes``; Member 8 converts bytes <-> Base64 at the API boundary,
which is why the field names below are the guide's JSON names without the ``_b64`` suffix):

    {"version": "1.0", "package_id": "pkg_<8 hex>", "mode": str,
     "algorithms": {"symmetric", "classical_kem", "pqc_kem", "kdf"},
     "hkdf_salt": bytes (16), "context_info": str,
     "rsa_wrapped_secret": bytes | None, "mlkem_ciphertext": bytes | None,
     "nonce": bytes (12), "auth_tag": bytes (16), "ciphertext": bytes}

Fields that a mode does not use are ``None``.

Integration with the other members
----------------------------------
When this file lives inside the team project it automatically uses:
    modules.symmetric_crypto.aes_gcm   -> encrypt_aes_gcm / decrypt_aes_gcm   (Member 3)
    modules.post_quantum.mlkem_768     -> encapsulate_mlkem / decapsulate_mlkem (Member 5)
Standalone, it falls back to a built-in AES-256-GCM that follows Member 3's contract, and
PQC_HYBRID fails closed with ``BackendUnavailableError`` (there is no ML-KEM to call).
``configure_backends`` can override any of the four functions.

Run the self-tests
------------------
    python hybrid_engine.py
    pytest hybrid_engine.py -v

Requirements
------------
    pip install cryptography
    (rsa_oaep.py must sit next to this file, or be importable as
     modules.rsa_crypto.rsa_oaep inside the team project.)
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import hmac
import os
import unittest

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

try:  # inside the team project
    from modules.rsa_crypto.rsa_oaep import (
        RSAOAEPError,
        generate_rsa_keys,
        unwrap_secret_rsa,
        wrap_secret_rsa,
    )
except ModuleNotFoundError:  # standalone: rsa_oaep.py in the same folder
    from rsa_oaep import (
        RSAOAEPError,
        generate_rsa_keys,
        unwrap_secret_rsa,
        wrap_secret_rsa,
    )

__all__ = [
    "MODE_AES_ONLY",
    "MODE_RSA_HYBRID",
    "MODE_PQC_HYBRID",
    "SUPPORTED_MODES",
    "HybridCryptoError",
    "HybridDecryptionError",
    "BackendUnavailableError",
    "derive_hybrid_key",
    "hybrid_encrypt",
    "hybrid_decrypt",
    "configure_backends",
]

# --------------------------------------------------------------------------- #
# Constants (the values come from the team guide)
# --------------------------------------------------------------------------- #
MODE_AES_ONLY = "AES_ONLY"
MODE_RSA_HYBRID = "RSA_HYBRID"
MODE_PQC_HYBRID = "PQC_HYBRID"
SUPPORTED_MODES = (MODE_AES_ONLY, MODE_RSA_HYBRID, MODE_PQC_HYBRID)

PACKAGE_VERSION = "1.0"
CONTEXT_PREFIX = "NeuroCrypt-v1|"
KEY_SIZE = 32        # AES-256 key / derived key length
SECRET_SIZE = 32     # S_RSA and S_KEM length
SALT_SIZE = 16       # hkdf_salt
NONCE_SIZE = 12      # AES-GCM nonce
TAG_SIZE = 16        # AES-GCM authentication tag

_DECRYPTION_FAILED = "Decryption failed: wrong key, wrong context, or the package was modified."


class HybridCryptoError(ValueError):
    """Invalid usage or malformed input (missing key, unknown mode, bad package, ...)."""


class HybridDecryptionError(HybridCryptoError):
    """A cryptographic step failed during decryption. Fail-closed: no plaintext is returned."""


class BackendUnavailableError(HybridCryptoError):
    """A required backend (for example ML-KEM) is not available."""


# --------------------------------------------------------------------------- #
# Backends: Member 3 (AES-256-GCM) and Member 5 (ML-KEM-768)
# --------------------------------------------------------------------------- #
def _builtin_encrypt_aes_gcm(plaintext: bytes, key: bytes, aad: bytes = b"") -> dict:
    """Standalone fallback that follows Member 3's contract: {"nonce", "ciphertext", "tag"}."""
    nonce = os.urandom(NONCE_SIZE)
    sealed = AESGCM(key).encrypt(nonce, plaintext, aad)
    return {"nonce": nonce, "ciphertext": sealed[:-TAG_SIZE], "tag": sealed[-TAG_SIZE:]}


def _builtin_decrypt_aes_gcm(ciphertext: bytes, key: bytes, nonce: bytes, tag: bytes, aad: bytes = b"") -> bytes:
    return AESGCM(key).decrypt(nonce, ciphertext + tag, aad)


try:  # Member 3
    from modules.symmetric_crypto.aes_gcm import decrypt_aes_gcm as _decrypt_aes
    from modules.symmetric_crypto.aes_gcm import encrypt_aes_gcm as _encrypt_aes
except ImportError:
    _encrypt_aes = _builtin_encrypt_aes_gcm
    _decrypt_aes = _builtin_decrypt_aes_gcm

_MLKEM_IMPORT_ERROR = ""
try:  # Member 5
    from modules.post_quantum.mlkem_768 import decapsulate_mlkem as _decapsulate_mlkem
    from modules.post_quantum.mlkem_768 import encapsulate_mlkem as _encapsulate_mlkem
except ImportError as _exc:
    _encapsulate_mlkem = None
    _decapsulate_mlkem = None
    _MLKEM_IMPORT_ERROR = f" (import failed: {_exc})"


def configure_backends(
    *,
    encrypt_aes=None,
    decrypt_aes=None,
    encapsulate_mlkem=None,
    decapsulate_mlkem=None,
) -> None:
    """
    Override the AES / ML-KEM functions. ``None`` keeps the current one. Signatures follow the
    members' contracts:
        encrypt_aes(plaintext, key, aad=b"")                -> {"nonce", "ciphertext", "tag"}
        decrypt_aes(ciphertext, key, nonce, tag, aad=b"")   -> plaintext
        encapsulate_mlkem(public_key)                       -> (ciphertext, shared_secret)
        decapsulate_mlkem(ciphertext, private_key)          -> shared_secret
    """
    global _encrypt_aes, _decrypt_aes, _encapsulate_mlkem, _decapsulate_mlkem
    if encrypt_aes is not None:
        _encrypt_aes = encrypt_aes
    if decrypt_aes is not None:
        _decrypt_aes = decrypt_aes
    if encapsulate_mlkem is not None:
        _encapsulate_mlkem = encapsulate_mlkem
    if decapsulate_mlkem is not None:
        _decapsulate_mlkem = decapsulate_mlkem


def _require_mlkem() -> None:
    if _encapsulate_mlkem is None or _decapsulate_mlkem is None:
        raise BackendUnavailableError(
            "PQC_HYBRID requires the ML-KEM module (modules.post_quantum.mlkem_768) "
            f"or configure_backends(...){_MLKEM_IMPORT_ERROR}."
        )


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _require_bytes(value, name: str) -> bytes:
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise HybridCryptoError(f"{name} must be bytes, got {type(value).__name__}.")
    return bytes(value)


def _require_secret(value, name: str) -> bytes:
    value = _require_bytes(value, name)
    if len(value) != SECRET_SIZE:
        raise HybridCryptoError(f"{name} must be exactly {SECRET_SIZE} bytes, got {len(value)}.")
    return value


def _validate_mode(mode) -> str:
    if mode not in SUPPORTED_MODES:
        raise HybridCryptoError(f"Unsupported mode {mode!r}. Supported modes: {', '.join(SUPPORTED_MODES)}.")
    return mode


def _hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = KEY_SIZE) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=salt, info=info).derive(ikm)


def _context_for(mode: str) -> str:
    """The fixed, documented context string for a mode, e.g. 'NeuroCrypt-v1|PQC_HYBRID'."""
    return f"{CONTEXT_PREFIX}{mode}"


def _seal(key: bytes, plaintext: bytes, aad: bytes) -> tuple[bytes, bytes, bytes]:
    """AES-256-GCM through Member 3's contract. Returns (nonce, ciphertext, tag)."""
    result = _encrypt_aes(plaintext, key, aad=aad)
    try:
        nonce = _require_bytes(result["nonce"], "nonce")
        ciphertext = _require_bytes(result["ciphertext"], "ciphertext")
        tag = _require_bytes(result["tag"], "tag")
    except (KeyError, TypeError):
        raise HybridCryptoError('The AES backend must return {"nonce", "ciphertext", "tag"} as bytes.') from None
    if len(nonce) != NONCE_SIZE or len(tag) != TAG_SIZE:
        raise HybridCryptoError(f"The AES backend must return a {NONCE_SIZE}-byte nonce and a {TAG_SIZE}-byte tag.")
    return nonce, ciphertext, tag


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def derive_hybrid_key(rsa_secret: bytes, mlkem_secret: bytes, salt: bytes, info: bytes) -> bytes:
    """
    Derive a 32-byte AES key: ``HKDF-SHA256(IKM = S_RSA || S_KEM, salt, info)``.

    Each secret must be exactly 32 bytes, or empty when that component is not used
    (for example ``mlkem_secret=b""`` in RSA_HYBRID). At least one secret is required.
    """
    rsa_secret = _require_bytes(rsa_secret, "rsa_secret")
    mlkem_secret = _require_bytes(mlkem_secret, "mlkem_secret")
    salt = _require_bytes(salt, "salt")
    info = _require_bytes(info, "info")

    for name, value in (("rsa_secret", rsa_secret), ("mlkem_secret", mlkem_secret)):
        if len(value) not in (0, SECRET_SIZE):
            raise HybridCryptoError(f"{name} must be empty or exactly {SECRET_SIZE} bytes, got {len(value)}.")
    if not rsa_secret and not mlkem_secret:
        raise HybridCryptoError("At least one of rsa_secret / mlkem_secret is required.")

    return _hkdf_sha256(rsa_secret + mlkem_secret, salt, info)


def hybrid_encrypt(
    plaintext: bytes,
    mode: str,
    rsa_pub: bytes | None = None,
    mlkem_pub: bytes | None = None,
    *,
    symmetric_key: bytes | None = None,
) -> dict:
    """
    Encrypt ``plaintext`` and return a package (dict) for ``hybrid_decrypt``.

    AES_ONLY    requires ``symmetric_key`` (32 bytes).
    RSA_HYBRID  requires ``rsa_pub``.
    PQC_HYBRID  requires ``rsa_pub`` and ``mlkem_pub`` (and the ML-KEM module).
    """
    plaintext = _require_bytes(plaintext, "plaintext")
    mode = _validate_mode(mode)

    salt = os.urandom(SALT_SIZE)
    context_info = _context_for(mode)
    info = context_info.encode("utf-8")
    rsa_wrapped: bytes | None = None
    kem_ciphertext: bytes | None = None

    if mode == MODE_AES_ONLY:
        key = _hkdf_sha256(_require_secret(symmetric_key, "symmetric_key"), salt, info)

    elif mode == MODE_RSA_HYBRID:
        if rsa_pub is None:
            raise HybridCryptoError("RSA_HYBRID requires rsa_pub.")
        s_rsa = os.urandom(SECRET_SIZE)
        try:
            rsa_wrapped = wrap_secret_rsa(s_rsa, rsa_pub)
        except RSAOAEPError as exc:
            raise HybridCryptoError(f"RSA wrapping failed: {exc}") from exc
        key = derive_hybrid_key(s_rsa, b"", salt, info)

    else:  # MODE_PQC_HYBRID
        if rsa_pub is None or mlkem_pub is None:
            raise HybridCryptoError("PQC_HYBRID requires both rsa_pub and mlkem_pub.")
        _require_mlkem()
        s_rsa = os.urandom(SECRET_SIZE)
        try:
            rsa_wrapped = wrap_secret_rsa(s_rsa, rsa_pub)
        except RSAOAEPError as exc:
            raise HybridCryptoError(f"RSA wrapping failed: {exc}") from exc
        kem_ciphertext, s_kem = _encapsulate_mlkem(_require_bytes(mlkem_pub, "mlkem_pub"))
        kem_ciphertext = _require_bytes(kem_ciphertext, "ML-KEM ciphertext")
        s_kem = _require_secret(s_kem, "ML-KEM shared secret")
        key = derive_hybrid_key(s_rsa, s_kem, salt, info)

    nonce, ciphertext, tag = _seal(key, plaintext, info)
    return {
        "version": PACKAGE_VERSION,
        "package_id": "pkg_" + os.urandom(4).hex(),
        "mode": mode,
        "algorithms": {
            "symmetric": "AES-256-GCM",
            "classical_kem": "RSA-2048-OAEP-SHA256" if rsa_wrapped is not None else None,
            "pqc_kem": "ML-KEM-768" if kem_ciphertext is not None else None,
            "kdf": "HKDF-SHA256",
        },
        "hkdf_salt": salt,
        "context_info": context_info,
        "rsa_wrapped_secret": rsa_wrapped,
        "mlkem_ciphertext": kem_ciphertext,
        "nonce": nonce,
        "auth_tag": tag,
        "ciphertext": ciphertext,
    }


def _parse_package(package) -> dict:
    """Validate the package structure (no cryptography here). Raises HybridCryptoError."""
    if not isinstance(package, dict):
        raise HybridCryptoError("package must be a dict.")
    if package.get("version") != PACKAGE_VERSION:
        raise HybridCryptoError(f"Unsupported package version: {package.get('version')!r}.")
    mode = package.get("mode")
    if mode not in SUPPORTED_MODES:
        raise HybridCryptoError(f"Unsupported or missing package mode: {mode!r}.")

    def field(name: str, size: int | None = None) -> bytes:
        value = package.get(name)
        if not isinstance(value, (bytes, bytearray)):
            raise HybridCryptoError(f"Package field '{name}' is missing or is not bytes.")
        value = bytes(value)
        if size is not None and len(value) != size:
            raise HybridCryptoError(f"Package field '{name}' must be {size} bytes, got {len(value)}.")
        return value

    context_info = package.get("context_info")
    if not isinstance(context_info, str) or not context_info:
        raise HybridCryptoError("Package field 'context_info' is missing or is not a string.")
    try:
        info = context_info.encode("utf-8")
    except UnicodeEncodeError:
        raise HybridCryptoError("Package field 'context_info' is not valid text.") from None

    parsed = {
        "mode": mode,
        "info": info,
        "salt": field("hkdf_salt", SALT_SIZE),
        "nonce": field("nonce", NONCE_SIZE),
        "tag": field("auth_tag", TAG_SIZE),
        "ciphertext": field("ciphertext"),
        "rsa_wrapped_secret": None,
        "mlkem_ciphertext": None,
    }
    if mode in (MODE_RSA_HYBRID, MODE_PQC_HYBRID):
        parsed["rsa_wrapped_secret"] = field("rsa_wrapped_secret")
    if mode == MODE_PQC_HYBRID:
        parsed["mlkem_ciphertext"] = field("mlkem_ciphertext")
    return parsed


def hybrid_decrypt(
    package: dict,
    rsa_priv: bytes | None = None,
    mlkem_priv: bytes | None = None,
    *,
    expected_mode: str,
    symmetric_key: bytes | None = None,
) -> bytes:
    """
    Decrypt a package produced by ``hybrid_encrypt`` (fail-closed).

    * ``HybridCryptoError``      - malformed package or missing/invalid arguments.
    * ``HybridDecryptionError``  - a cryptographic step failed (wrong key, changed
                                   context_info, tampered package, ...).

    Neither case ever returns partial plaintext, and the function never falls back to a
    weaker mode than the one recorded in the package.
    """
    fields = _parse_package(package)
    mode = fields["mode"]

    if mode != _validate_mode(expected_mode):
        raise HybridCryptoError(f"Package mode {mode} does not match the expected mode {expected_mode}.")

    # Usage checks: they reveal nothing about secret material.
    if mode == MODE_AES_ONLY:
        sym_key = _require_secret(symmetric_key, "symmetric_key")
    elif mode == MODE_RSA_HYBRID:
        if rsa_priv is None:
            raise HybridCryptoError("RSA_HYBRID packages require rsa_priv.")
        rsa_priv = _require_bytes(rsa_priv, "rsa_priv")
    else:
        if rsa_priv is None or mlkem_priv is None:
            raise HybridCryptoError("PQC_HYBRID packages require both rsa_priv and mlkem_priv.")
        rsa_priv = _require_bytes(rsa_priv, "rsa_priv")
        mlkem_priv = _require_bytes(mlkem_priv, "mlkem_priv")
        _require_mlkem()

    info, salt = fields["info"], fields["salt"]

    # Cryptographic recovery: any failure at all is terminal (fail-closed).
    try:
        if mode == MODE_AES_ONLY:
            key = _hkdf_sha256(sym_key, salt, info)
        elif mode == MODE_RSA_HYBRID:
            s_rsa = unwrap_secret_rsa(fields["rsa_wrapped_secret"], rsa_priv)
            key = derive_hybrid_key(s_rsa, b"", salt, info)
        else:
            s_rsa = unwrap_secret_rsa(fields["rsa_wrapped_secret"], rsa_priv)
            s_kem = _require_secret(_decapsulate_mlkem(fields["mlkem_ciphertext"], mlkem_priv), "shared secret")
            key = derive_hybrid_key(s_rsa, s_kem, salt, info)
        plaintext = _decrypt_aes(fields["ciphertext"], key, fields["nonce"], fields["tag"], aad=info)
        return _require_bytes(plaintext, "plaintext")
    except Exception:  # noqa: BLE001 - deliberate: every failure must close, with one generic message
        raise HybridDecryptionError(_DECRYPTION_FAILED) from None


# =========================================================================== #
# Self-tests
# Run with:  python hybrid_engine.py      or:      pytest hybrid_engine.py -v
# =========================================================================== #
from cryptography.hazmat.primitives import serialization  # noqa: E402  (test-only imports)
from cryptography.hazmat.primitives.asymmetric.x25519 import (  # noqa: E402
    X25519PrivateKey,
    X25519PublicKey,
)

_PLAINTEXT = b"Top secret message for the hybrid encryption tests."


class _X25519TestKEM:
    """
    TEST-ONLY stand-in for Member 5's ML-KEM, with the same function contract:
        encapsulate_mlkem(public_key) -> (ciphertext, shared_secret)
        decapsulate_mlkem(ciphertext, private_key) -> shared_secret
    It is built on X25519 so it behaves like a real KEM (a wrong private key or a modified
    ciphertext yields a different secret, like ML-KEM's implicit rejection).
    It is NOT post-quantum and must never ship.
    """

    @staticmethod
    def generate_keypair() -> tuple[bytes, bytes]:
        private = X25519PrivateKey.generate()
        public_raw = private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        private_raw = private.private_bytes(
            serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
        )
        return public_raw, private_raw

    @staticmethod
    def _secret(shared: bytes, ciphertext: bytes, public_key: bytes) -> bytes:
        return _hkdf_sha256(shared, b"", b"test-kem" + ciphertext + public_key)

    @staticmethod
    def encapsulate_mlkem(public_key: bytes) -> tuple[bytes, bytes]:
        ephemeral = X25519PrivateKey.generate()
        ciphertext = ephemeral.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        shared = ephemeral.exchange(X25519PublicKey.from_public_bytes(public_key))
        return ciphertext, _X25519TestKEM._secret(shared, ciphertext, public_key)

    @staticmethod
    def decapsulate_mlkem(ciphertext: bytes, private_key: bytes) -> bytes:
        private = X25519PrivateKey.from_private_bytes(private_key)
        public_key = private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        shared = private.exchange(X25519PublicKey.from_public_bytes(ciphertext))
        return _X25519TestKEM._secret(shared, ciphertext, public_key)


@functools.lru_cache(maxsize=None)
def _rsa_keypair(index: int) -> tuple[bytes, bytes]:
    return generate_rsa_keys()


@functools.lru_cache(maxsize=None)
def _kem_keypair(index: int) -> tuple[bytes, bytes]:
    return _X25519TestKEM.generate_keypair()


@contextlib.contextmanager
def _kem_backend(encapsulate, decapsulate):
    """Temporarily install (or remove, with None) the ML-KEM functions."""
    global _encapsulate_mlkem, _decapsulate_mlkem
    previous = (_encapsulate_mlkem, _decapsulate_mlkem)
    _encapsulate_mlkem, _decapsulate_mlkem = encapsulate, decapsulate
    try:
        yield
    finally:
        _encapsulate_mlkem, _decapsulate_mlkem = previous


def _test_kem():
    return _kem_backend(_X25519TestKEM.encapsulate_mlkem, _X25519TestKEM.decapsulate_mlkem)


def _expect_error(exc_type, func, *args, **kwargs) -> Exception:
    try:
        func(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"Expected {exc_type.__name__} but no exception was raised")


def _flip_first_byte(data: bytes) -> bytes:
    return bytes([data[0] ^ 0x01]) + data[1:]


def _reference_hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = 32) -> bytes:
    """Independent HKDF implementation (RFC 5869) built from plain HMAC."""
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    okm, block, counter = b"", b"", 1
    while len(okm) < length:
        block = hmac.new(prk, block + info + bytes([counter]), hashlib.sha256).digest()
        okm += block
        counter += 1
    return okm[:length]


# ---- HKDF / derive_hybrid_key ------------------------------------------------ #
def test_hkdf_matches_rfc5869_test_vector():
    ikm = bytes.fromhex("0b" * 22)
    salt = bytes.fromhex("000102030405060708090a0b0c")
    info = bytes.fromhex("f0f1f2f3f4f5f6f7f8f9")
    expected = bytes.fromhex(
        "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf"
        "34007208d5b887185865"
    )
    assert _hkdf_sha256(ikm, salt, info, length=42) == expected


def test_derive_hybrid_key_matches_reference_hkdf():
    s_rsa, s_kem = os.urandom(32), os.urandom(32)
    salt, info = os.urandom(16), b"NeuroCrypt-v1|PQC_HYBRID"
    expected = _reference_hkdf_sha256(s_rsa + s_kem, salt, info)
    assert derive_hybrid_key(s_rsa, s_kem, salt, info) == expected


def test_derive_hybrid_key_is_deterministic_and_32_bytes():
    s_rsa, s_kem, salt, info = os.urandom(32), os.urandom(32), os.urandom(16), b"ctx"
    first = derive_hybrid_key(s_rsa, s_kem, salt, info)
    assert len(first) == 32
    assert first == derive_hybrid_key(s_rsa, s_kem, salt, info)


def test_derive_hybrid_key_depends_on_every_input():
    s_rsa, s_kem, salt, info = os.urandom(32), os.urandom(32), os.urandom(16), b"ctx"
    base = derive_hybrid_key(s_rsa, s_kem, salt, info)
    assert derive_hybrid_key(os.urandom(32), s_kem, salt, info) != base
    assert derive_hybrid_key(s_rsa, os.urandom(32), salt, info) != base
    assert derive_hybrid_key(s_rsa, s_kem, os.urandom(16), info) != base
    assert derive_hybrid_key(s_rsa, s_kem, salt, b"other-ctx") != base
    assert derive_hybrid_key(s_kem, s_rsa, salt, info) != base  # order matters


def test_derive_hybrid_key_rejects_bad_input():
    good = os.urandom(32)
    salt = os.urandom(16)
    _expect_error(HybridCryptoError, derive_hybrid_key, good[:31], good, salt, b"x")
    _expect_error(HybridCryptoError, derive_hybrid_key, good, good + b"\x00", salt, b"x")
    _expect_error(HybridCryptoError, derive_hybrid_key, b"", b"", salt, b"x")
    _expect_error(HybridCryptoError, derive_hybrid_key, "text", good, salt, b"x")
    assert len(derive_hybrid_key(good, b"", salt, b"x")) == 32  # RSA-only is allowed


def test_derived_key_matches_on_both_sides():
    """Sender and receiver recover the same secrets, so they derive the same key."""
    rsa_pub, rsa_priv = _rsa_keypair(0)
    kem_pub, kem_priv = _kem_keypair(0)
    salt, info = os.urandom(16), b"NeuroCrypt-v1|PQC_HYBRID"

    s_rsa_sender = os.urandom(32)
    wrapped = wrap_secret_rsa(s_rsa_sender, rsa_pub)
    kem_ct, s_kem_sender = _X25519TestKEM.encapsulate_mlkem(kem_pub)
    sender_key = derive_hybrid_key(s_rsa_sender, s_kem_sender, salt, info)

    s_rsa_receiver = unwrap_secret_rsa(wrapped, rsa_priv)
    s_kem_receiver = _X25519TestKEM.decapsulate_mlkem(kem_ct, kem_priv)
    receiver_key = derive_hybrid_key(s_rsa_receiver, s_kem_receiver, salt, info)

    assert sender_key == receiver_key


def test_package_follows_team_guide_key_schedule():
    """Recompute K_AES independently exactly as the guide defines it and decrypt by hand."""
    rsa_pub, rsa_priv = _rsa_keypair(0)
    kem_pub, kem_priv = _kem_keypair(0)
    with _test_kem():
        package = hybrid_encrypt(_PLAINTEXT, MODE_PQC_HYBRID, rsa_pub=rsa_pub, mlkem_pub=kem_pub)
        s_rsa = unwrap_secret_rsa(package["rsa_wrapped_secret"], rsa_priv)
        s_kem = _X25519TestKEM.decapsulate_mlkem(package["mlkem_ciphertext"], kem_priv)
    info = b"NeuroCrypt-v1|PQC_HYBRID"
    k_aes = _reference_hkdf_sha256(s_rsa + s_kem, package["hkdf_salt"], info)
    sealed = package["ciphertext"] + package["auth_tag"]
    assert AESGCM(k_aes).decrypt(package["nonce"], sealed, info) == _PLAINTEXT


# ---- Round trips ------------------------------------------------------------- #
def test_roundtrip_aes_only():
    key = os.urandom(32)
    package = hybrid_encrypt(_PLAINTEXT, MODE_AES_ONLY, symmetric_key=key)
    assert package["rsa_wrapped_secret"] is None and package["mlkem_ciphertext"] is None
    assert hybrid_decrypt(package, symmetric_key=key, expected_mode=MODE_AES_ONLY) == _PLAINTEXT


def test_roundtrip_rsa_hybrid():
    rsa_pub, rsa_priv = _rsa_keypair(0)
    package = hybrid_encrypt(_PLAINTEXT, MODE_RSA_HYBRID, rsa_pub=rsa_pub)
    assert len(package["rsa_wrapped_secret"]) == 256 and package["mlkem_ciphertext"] is None
    assert hybrid_decrypt(package, rsa_priv=rsa_priv, expected_mode=MODE_RSA_HYBRID) == _PLAINTEXT


def test_roundtrip_pqc_hybrid():
    rsa_pub, rsa_priv = _rsa_keypair(0)
    kem_pub, kem_priv = _kem_keypair(0)
    with _test_kem():
        package = hybrid_encrypt(_PLAINTEXT, MODE_PQC_HYBRID, rsa_pub=rsa_pub, mlkem_pub=kem_pub)
        assert package["rsa_wrapped_secret"] and package["mlkem_ciphertext"]
        assert hybrid_decrypt(
            package,
            rsa_priv=rsa_priv,
            mlkem_priv=kem_priv,
            expected_mode=MODE_PQC_HYBRID,
        ) == _PLAINTEXT


def test_roundtrip_with_real_member5_module_if_available():
    """Uses the real ML-KEM-768 module when this file runs inside the team project."""
    if _encapsulate_mlkem is None:
        raise unittest.SkipTest("modules.post_quantum.mlkem_768 is not available (standalone run)")
    from modules.post_quantum.mlkem_768 import generate_mlkem_keys

    rsa_pub, rsa_priv = _rsa_keypair(0)
    kem_pub, kem_priv = generate_mlkem_keys()
    assert len(kem_pub) == 1184
    package = hybrid_encrypt(_PLAINTEXT, MODE_PQC_HYBRID, rsa_pub=rsa_pub, mlkem_pub=kem_pub)
    assert len(package["mlkem_ciphertext"]) == 1088
    assert hybrid_decrypt(
        package,
        rsa_priv=rsa_priv,
        mlkem_priv=kem_priv,
        expected_mode=MODE_PQC_HYBRID,
    ) == _PLAINTEXT
    _, wrong_kem_priv = generate_mlkem_keys()
    _expect_error(
        HybridDecryptionError,
        hybrid_decrypt,
        package,
        rsa_priv,
        wrong_kem_priv,
        expected_mode=MODE_PQC_HYBRID,
    )


def test_roundtrip_empty_and_large_plaintext():
    rsa_pub, rsa_priv = _rsa_keypair(0)
    for data in (b"", os.urandom(1024 * 1024)):
        package = hybrid_encrypt(data, MODE_RSA_HYBRID, rsa_pub=rsa_pub)
        assert hybrid_decrypt(
            package,
            rsa_priv=rsa_priv,
            expected_mode=MODE_RSA_HYBRID,
        ) == data


def test_package_schema_matches_team_guide():
    rsa_pub, _ = _rsa_keypair(0)
    kem_pub, _ = _kem_keypair(0)
    with _test_kem():
        package = hybrid_encrypt(_PLAINTEXT, MODE_PQC_HYBRID, rsa_pub=rsa_pub, mlkem_pub=kem_pub)
    assert set(package) == {
        "version", "package_id", "mode", "algorithms", "hkdf_salt", "context_info",
        "rsa_wrapped_secret", "mlkem_ciphertext", "nonce", "auth_tag", "ciphertext",
    }
    assert package["version"] == "1.0"
    assert package["package_id"].startswith("pkg_") and len(package["package_id"]) == 12
    assert package["mode"] == MODE_PQC_HYBRID
    assert package["context_info"] == "NeuroCrypt-v1|PQC_HYBRID"
    assert package["algorithms"] == {
        "symmetric": "AES-256-GCM",
        "classical_kem": "RSA-2048-OAEP-SHA256",
        "pqc_kem": "ML-KEM-768",
        "kdf": "HKDF-SHA256",
    }
    assert len(package["hkdf_salt"]) == 16 and len(package["nonce"]) == 12 and len(package["auth_tag"]) == 16
    assert len(package["rsa_wrapped_secret"]) == 256
    assert len(package["ciphertext"]) == len(_PLAINTEXT)  # the tag is stored separately
    for name in ("hkdf_salt", "context_info", "rsa_wrapped_secret", "mlkem_ciphertext",
                 "nonce", "auth_tag", "ciphertext"):
        assert package[name] is not None


def test_context_info_is_fixed_per_mode():
    rsa_pub, _ = _rsa_keypair(0)
    key = os.urandom(32)
    assert hybrid_encrypt(_PLAINTEXT, MODE_AES_ONLY, symmetric_key=key)["context_info"] == "NeuroCrypt-v1|AES_ONLY"
    assert hybrid_encrypt(_PLAINTEXT, MODE_RSA_HYBRID, rsa_pub=rsa_pub)["context_info"] == "NeuroCrypt-v1|RSA_HYBRID"


def test_per_message_uniqueness():
    rsa_pub, _ = _rsa_keypair(0)
    first = hybrid_encrypt(_PLAINTEXT, MODE_RSA_HYBRID, rsa_pub=rsa_pub)
    second = hybrid_encrypt(_PLAINTEXT, MODE_RSA_HYBRID, rsa_pub=rsa_pub)
    for field in ("package_id", "hkdf_salt", "nonce", "rsa_wrapped_secret", "ciphertext", "auth_tag"):
        assert first[field] != second[field], f"{field} must be unique per message"


# ---- Fail-closed behavior ---------------------------------------------------- #
def test_wrong_rsa_key_fails():
    rsa_pub, _ = _rsa_keypair(0)
    _, wrong_rsa_priv = _rsa_keypair(1)
    package = hybrid_encrypt(_PLAINTEXT, MODE_RSA_HYBRID, rsa_pub=rsa_pub)
    _expect_error(
        HybridDecryptionError,
        hybrid_decrypt,
        package,
        wrong_rsa_priv,
        expected_mode=MODE_RSA_HYBRID,
    )

    kem_pub, kem_priv = _kem_keypair(0)
    with _test_kem():
        pqc_package = hybrid_encrypt(_PLAINTEXT, MODE_PQC_HYBRID, rsa_pub=rsa_pub, mlkem_pub=kem_pub)
        _expect_error(
            HybridDecryptionError,
            hybrid_decrypt,
            pqc_package,
            wrong_rsa_priv,
            kem_priv,
            expected_mode=MODE_PQC_HYBRID,
        )


def test_wrong_mlkem_key_fails():
    rsa_pub, rsa_priv = _rsa_keypair(0)
    kem_pub, _ = _kem_keypair(0)
    _, wrong_kem_priv = _kem_keypair(1)
    with _test_kem():
        package = hybrid_encrypt(_PLAINTEXT, MODE_PQC_HYBRID, rsa_pub=rsa_pub, mlkem_pub=kem_pub)
        _expect_error(
            HybridDecryptionError,
            hybrid_decrypt,
            package,
            rsa_priv,
            wrong_kem_priv,
            expected_mode=MODE_PQC_HYBRID,
        )


def test_changed_context_info_fails():
    rsa_pub, rsa_priv = _rsa_keypair(0)
    package = hybrid_encrypt(_PLAINTEXT, MODE_RSA_HYBRID, rsa_pub=rsa_pub)
    for changed in ("NeuroCrypt-v1|PQC_HYBRID", "NeuroCrypt-v2|RSA_HYBRID", "NeuroCrypt-v1|RSA_HYBRID "):
        tampered = dict(package, context_info=changed)
        _expect_error(
            HybridDecryptionError,
            hybrid_decrypt,
            tampered,
            rsa_priv,
            expected_mode=MODE_RSA_HYBRID,
        )
    assert hybrid_decrypt(
        package,
        rsa_priv=rsa_priv,
        expected_mode=MODE_RSA_HYBRID,
    ) == _PLAINTEXT  # original still works


def test_tampered_package_fields_fail():
    rsa_pub, rsa_priv = _rsa_keypair(0)
    kem_pub, kem_priv = _kem_keypair(0)
    with _test_kem():
        package = hybrid_encrypt(_PLAINTEXT, MODE_PQC_HYBRID, rsa_pub=rsa_pub, mlkem_pub=kem_pub)
        for field in ("ciphertext", "nonce", "hkdf_salt", "auth_tag", "rsa_wrapped_secret", "mlkem_ciphertext"):
            tampered = dict(package, **{field: _flip_first_byte(package[field])})
            _expect_error(
                HybridDecryptionError,
                hybrid_decrypt,
                tampered,
                rsa_priv,
                kem_priv,
                expected_mode=MODE_PQC_HYBRID,
            )
        truncated = dict(package, ciphertext=package["ciphertext"][:-1])
        _expect_error(
            HybridDecryptionError,
            hybrid_decrypt,
            truncated,
            rsa_priv,
            kem_priv,
            expected_mode=MODE_PQC_HYBRID,
        )
        cut_tag = dict(package, auth_tag=package["auth_tag"][:-1])
        _expect_error(
            HybridCryptoError,
            hybrid_decrypt,
            cut_tag,
            rsa_priv,
            kem_priv,
            expected_mode=MODE_PQC_HYBRID,
        )


def test_mode_downgrade_in_package_fails():
    """Relabeling a PQC_HYBRID package as RSA_HYBRID must not decrypt."""
    rsa_pub, rsa_priv = _rsa_keypair(0)
    kem_pub, kem_priv = _kem_keypair(0)
    with _test_kem():
        package = hybrid_encrypt(_PLAINTEXT, MODE_PQC_HYBRID, rsa_pub=rsa_pub, mlkem_pub=kem_pub)
        for context in (package["context_info"], "NeuroCrypt-v1|RSA_HYBRID"):
            downgraded = dict(package, mode=MODE_RSA_HYBRID, context_info=context)
            _expect_error(
                HybridDecryptionError,
                hybrid_decrypt,
                downgraded,
                rsa_priv,
                kem_priv,
                expected_mode=MODE_PQC_HYBRID,
            )


def test_pqc_package_never_decrypts_with_rsa_key_alone():
    rsa_pub, rsa_priv = _rsa_keypair(0)
    kem_pub, _ = _kem_keypair(0)
    with _test_kem():
        package = hybrid_encrypt(_PLAINTEXT, MODE_PQC_HYBRID, rsa_pub=rsa_pub, mlkem_pub=kem_pub)
        _expect_error(
            HybridCryptoError,
            hybrid_decrypt,
            package,
            rsa_priv,
            expected_mode=MODE_PQC_HYBRID,
        )


def test_expected_mode_is_enforced():
    rsa_pub, rsa_priv = _rsa_keypair(0)
    package = hybrid_encrypt(_PLAINTEXT, MODE_RSA_HYBRID, rsa_pub=rsa_pub)
    _expect_error(HybridCryptoError, hybrid_decrypt, package, rsa_priv, expected_mode=MODE_PQC_HYBRID)
    assert hybrid_decrypt(package, rsa_priv=rsa_priv, expected_mode=MODE_RSA_HYBRID) == _PLAINTEXT


def test_failure_messages_are_generic():
    rsa_pub, rsa_priv = _rsa_keypair(0)
    _, wrong_rsa_priv = _rsa_keypair(1)
    package = hybrid_encrypt(_PLAINTEXT, MODE_RSA_HYBRID, rsa_pub=rsa_pub)
    wrong_key = _expect_error(
        HybridDecryptionError,
        hybrid_decrypt,
        package,
        wrong_rsa_priv,
        expected_mode=MODE_RSA_HYBRID,
    )
    tampered = _expect_error(
        HybridDecryptionError,
        hybrid_decrypt,
        dict(package, ciphertext=_flip_first_byte(package["ciphertext"])),
        rsa_priv,
        expected_mode=MODE_RSA_HYBRID,
    )
    assert str(wrong_key) == str(tampered)


# ---- Mode-specific requirements ---------------------------------------------- #
def test_aes_only_key_handling():
    key = os.urandom(32)
    package = hybrid_encrypt(_PLAINTEXT, MODE_AES_ONLY, symmetric_key=key)
    _expect_error(
        HybridDecryptionError,
        hybrid_decrypt,
        package,
        symmetric_key=os.urandom(32),
        expected_mode=MODE_AES_ONLY,
    )
    _expect_error(
        HybridCryptoError,
        hybrid_decrypt,
        package,
        expected_mode=MODE_AES_ONLY,
    )
    _expect_error(
        HybridCryptoError,
        hybrid_decrypt,
        package,
        symmetric_key=key[:16],
        expected_mode=MODE_AES_ONLY,
    )
    _expect_error(HybridCryptoError, hybrid_encrypt, _PLAINTEXT, MODE_AES_ONLY)


def test_pqc_requires_both_public_keys_and_the_mlkem_module():
    rsa_pub, _ = _rsa_keypair(0)
    kem_pub, _ = _kem_keypair(0)
    with _test_kem():
        _expect_error(HybridCryptoError, hybrid_encrypt, _PLAINTEXT, MODE_PQC_HYBRID, rsa_pub, None)
        _expect_error(HybridCryptoError, hybrid_encrypt, _PLAINTEXT, MODE_PQC_HYBRID, None, kem_pub)
    with _kem_backend(None, None):
        _expect_error(BackendUnavailableError, hybrid_encrypt, _PLAINTEXT, MODE_PQC_HYBRID, rsa_pub, kem_pub)


def test_rsa_hybrid_requires_rsa_public_key():
    _expect_error(HybridCryptoError, hybrid_encrypt, _PLAINTEXT, MODE_RSA_HYBRID)
    _expect_error(HybridCryptoError, hybrid_encrypt, _PLAINTEXT, MODE_RSA_HYBRID, b"not a pem")


def test_invalid_arguments_are_rejected():
    rsa_pub, rsa_priv = _rsa_keypair(0)
    _expect_error(HybridCryptoError, hybrid_encrypt, _PLAINTEXT, "ROT13", rsa_pub)
    _expect_error(HybridCryptoError, hybrid_encrypt, "text", MODE_RSA_HYBRID, rsa_pub)
    package = hybrid_encrypt(_PLAINTEXT, MODE_RSA_HYBRID, rsa_pub=rsa_pub)
    _expect_error(
        HybridCryptoError,
        hybrid_decrypt,
        package,
        expected_mode=MODE_RSA_HYBRID,
    )  # missing rsa_priv
    _expect_error(
        HybridCryptoError,
        hybrid_decrypt,
        "not a dict",
        rsa_priv,
        expected_mode=MODE_RSA_HYBRID,
    )
    _expect_error(
        HybridCryptoError,
        hybrid_decrypt,
        dict(package, version="9.9"),
        rsa_priv,
        expected_mode=MODE_RSA_HYBRID,
    )
    _expect_error(
        HybridCryptoError,
        hybrid_decrypt,
        dict(package, mode="ROT13"),
        rsa_priv,
        expected_mode=MODE_RSA_HYBRID,
    )
    _expect_error(
        HybridCryptoError,
        hybrid_decrypt,
        {k: v for k, v in package.items() if k != "hkdf_salt"},
        rsa_priv,
        expected_mode=MODE_RSA_HYBRID,
    )
    _expect_error(
        HybridCryptoError,
        hybrid_decrypt,
        dict(package, nonce=b"short"),
        rsa_priv,
        expected_mode=MODE_RSA_HYBRID,
    )
    _expect_error(
        HybridCryptoError,
        hybrid_decrypt,
        dict(package, context_info=b"bytes-not-str"),
        rsa_priv,
        expected_mode=MODE_RSA_HYBRID,
    )


def test_aes_backend_follows_member3_contract_and_can_be_replaced():
    calls = {"encrypt": 0, "decrypt": 0}

    def counting_encrypt(plaintext, key, aad=b""):
        calls["encrypt"] += 1
        return _builtin_encrypt_aes_gcm(plaintext, key, aad)

    def counting_decrypt(ciphertext, key, nonce, tag, aad=b""):
        calls["decrypt"] += 1
        return _builtin_decrypt_aes_gcm(ciphertext, key, nonce, tag, aad)

    global _encrypt_aes, _decrypt_aes
    previous = (_encrypt_aes, _decrypt_aes)
    try:
        configure_backends(encrypt_aes=counting_encrypt, decrypt_aes=counting_decrypt)
        rsa_pub, rsa_priv = _rsa_keypair(0)
        package = hybrid_encrypt(_PLAINTEXT, MODE_RSA_HYBRID, rsa_pub=rsa_pub)
        assert hybrid_decrypt(
            package,
            rsa_priv=rsa_priv,
            expected_mode=MODE_RSA_HYBRID,
        ) == _PLAINTEXT
        assert calls == {"encrypt": 1, "decrypt": 1}

        configure_backends(encrypt_aes=lambda plaintext, key, aad=b"": {"nonce": b"\x00" * 12})
        _expect_error(HybridCryptoError, hybrid_encrypt, _PLAINTEXT, MODE_RSA_HYBRID, rsa_pub)
    finally:
        _encrypt_aes, _decrypt_aes = previous


def _run_self_tests() -> int:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    print("Running hybrid_engine self-tests\n")
    failed = skipped = 0
    for name, func in tests:
        try:
            func()
            print(f"  PASS  {name}")
        except unittest.SkipTest as exc:
            skipped += 1
            print(f"  SKIP  {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")

    # Demo of all three modes
    rsa_pub, rsa_priv = _rsa_keypair(0)
    kem_pub, kem_priv = _kem_keypair(0)
    sym_key = os.urandom(32)
    message = b"Demo message for the hybrid engine."
    print("\n--- Demo (the ML-KEM functions here are a test stand-in) ---")
    with _test_kem():
        demos = (
            (MODE_AES_ONLY, dict(symmetric_key=sym_key), dict(symmetric_key=sym_key)),
            (MODE_RSA_HYBRID, dict(rsa_pub=rsa_pub), dict(rsa_priv=rsa_priv)),
            (MODE_PQC_HYBRID, dict(rsa_pub=rsa_pub, mlkem_pub=kem_pub), dict(rsa_priv=rsa_priv, mlkem_priv=kem_priv)),
        )
        for mode, enc_kwargs, dec_kwargs in demos:
            package = hybrid_encrypt(message, mode, **enc_kwargs)
            ok = hybrid_decrypt(
                package,
                expected_mode=mode,
                **dec_kwargs,
            ) == message
            sizes = ", ".join(
                f"{k}={len(v)}B" for k, v in package.items() if isinstance(v, bytes) and v
            )
            print(f"{mode:<11} round trip OK: {ok}  ({sizes})")

    passed = len(tests) - failed - skipped
    print(f"\n{passed}/{len(tests)} tests passed" + (f", {skipped} skipped" if skipped else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_self_tests())
