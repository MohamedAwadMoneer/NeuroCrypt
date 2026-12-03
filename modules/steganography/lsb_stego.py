"""
modules/steganography/lsb_stego.py
==================================
Member 6 - Image Steganography & Integrity (LSB + PSNR/MSE)

إخفاء الحزم المشفرة (bytes) داخل البت الأقل أهمية (LSB) لقنوات RGB في صورة PNG/BMP،
مع قياس جودة الصورة (PSNR / MSE) والتحقق من سلامة البيانات ببصمة SHA-256.

الواجهة العامة (Public API) - بالظبط زي المطلوب:
    check_image_capacity(image_bytes, payload_size) -> {"fits", "max_bytes", "required_bytes"}
    embed_payload(image_bytes, payload)             -> {"stego_png_bytes", "psnr", "mse", "sha256"}
    extract_payload(stego_image_bytes)              -> {"payload", "sha256", "integrity_valid"}

شكل البيانات المخفية داخل الصورة (بالترتيب):
    [ 4 bytes: طول الحزمة (big-endian) ][ 32 bytes: SHA-256 للحزمة ][ الحزمة نفسها ]

التشغيل المباشر (بيشغّل الاختبارات الذاتية):
    python lsb_stego.py

أو بـ pytest (نفس الاختبارات):
    pytest lsb_stego.py -v

المتطلبات:
    pip install pillow numpy
"""

from __future__ import annotations

import hashlib
import hmac
import io
import math
import struct

import numpy as np
from PIL import Image, UnidentifiedImageError

# --------------------------------------------------------------------------- #
# الثوابت
# --------------------------------------------------------------------------- #
LEN_FIELD_SIZE = 4                                   # طول الحزمة (struct '>I')
HASH_FIELD_SIZE = 32                                 # SHA-256 digest
HEADER_SIZE = LEN_FIELD_SIZE + HASH_FIELD_SIZE       # = 36 بايت
ALLOWED_FORMATS = {"PNG", "BMP"}                     # صيغ غير مضغوطة بفقدان
LOSSY_FORMATS = {"JPEG", "MPO", "WEBP"}              # بتدمّر بتات الـ LSB
MAX_PSNR = 100.0                                     # سقف PSNR لو الصورتين متطابقتين (MSE = 0)
PSNR_TARGET_DB = 40.0                                # الهدف: PSNR > 40 dB


# --------------------------------------------------------------------------- #
# دوال مساعدة داخلية
# --------------------------------------------------------------------------- #
def _as_bytes(value, name: str) -> bytes:
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise TypeError(f"{name} لازم يكون bytes، لكن جه {type(value).__name__}")
    return bytes(value)


def _open_lossless_image(image_bytes) -> Image.Image:
    """يفتح الصورة ويتأكد إنها PNG أو BMP فقط، ويرفض JPEG/WebP وأي صيغة تانية."""
    data = _as_bytes(image_bytes, "image_bytes")
    try:
        img = Image.open(io.BytesIO(data))
        width, height = img.size
        if (
            Image.MAX_IMAGE_PIXELS is not None
            and width * height > Image.MAX_IMAGE_PIXELS
        ):
            raise ValueError("الصورة أكبر من الحد الآمن لفك الضغط.")
        img.load()
    except Image.DecompressionBombError as exc:
        raise ValueError("الصورة أكبر من الحد الآمن لفك الضغط.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError("الملف ده مش صورة صالحة أو تالف، ومقدرتش أقرأه.") from exc

    fmt = (img.format or "").upper()
    if fmt in LOSSY_FORMATS:
        raise ValueError(
            f"صيغة {fmt} مضغوطة بفقدان (Lossy) والضغط بيدمّر بتات الـ LSB. "
            "استخدم صورة PNG أو BMP بدلها."
        )
    if fmt not in ALLOWED_FORMATS:
        raise ValueError(
            f"الصيغة '{fmt or 'غير معروفة'}' مش مدعومة. المسموح PNG أو BMP فقط."
        )
    return img


def _to_rgb_array(img: Image.Image):
    """يرجّع (مصفوفة RGB بشكل HxWx3 من نوع uint8, قناة ألفا أو None)."""
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
        return rgba[..., :3].copy(), rgba[..., 3].copy()
    return np.array(img.convert("RGB"), dtype=np.uint8), None


def _max_payload_bytes(width: int, height: int) -> int:
    """السعة الفعلية للحزمة = (w * h * 3 // 8) - 36 بايت (الـ Header)."""
    return max(0, (width * height * 3) // 8 - HEADER_SIZE)


def _mse_psnr(original: np.ndarray, modified: np.ndarray):
    """يحسب MSE و PSNR بين صورتين (بنفس الأبعاد)."""
    changed_samples = int(np.count_nonzero(original != modified))
    total_samples = original.size
    mse = changed_samples / total_samples if total_samples else float("nan")
    if mse == 0.0:
        return 0.0, MAX_PSNR
    psnr = 10.0 * math.log10((255.0 ** 2) / mse)
    return mse, min(psnr, MAX_PSNR)


# --------------------------------------------------------------------------- #
# الواجهة العامة (Public API)
# --------------------------------------------------------------------------- #
def check_image_capacity(image_bytes: bytes, payload_size: int) -> dict:
    """Returns {"fits": bool, "max_bytes": int, "required_bytes": int}."""
    if not isinstance(payload_size, int) or isinstance(payload_size, bool) or payload_size < 0:
        raise ValueError("payload_size لازم يكون رقم صحيح موجب.")

    img = _open_lossless_image(image_bytes)
    width, height = img.size
    max_bytes = _max_payload_bytes(width, height)
    return {
        "fits": payload_size <= max_bytes,
        "max_bytes": max_bytes,
        "required_bytes": payload_size,
    }


def embed_payload(image_bytes: bytes, payload: bytes) -> dict:
    """
    Accepts lossless PNG/BMP only. Checks capacity, embeds [4B len + 32B sha256 + payload].
    Returns {"stego_png_bytes": bytes, "psnr": float, "mse": float, "sha256": str}.
    """
    payload = _as_bytes(payload, "payload")
    if len(payload) == 0:
        raise ValueError("الحزمة (payload) فاضية، مفيش حاجة تتخبّى.")

    img = _open_lossless_image(image_bytes)
    rgb, alpha = _to_rgb_array(img)
    height, width, _ = rgb.shape

    # فحص السعة قبل الإخفاء
    max_bytes = _max_payload_bytes(width, height)
    if len(payload) > max_bytes:
        raise ValueError(
            f"الصورة صغيرة: أقصى سعة {max_bytes} بايت، لكن الحزمة {len(payload)} بايت "
            f"(غير الـ Header بتاع {HEADER_SIZE} بايت). استخدم صورة أكبر."
        )

    # بناء البلوك: [len][sha256][payload]
    digest = hashlib.sha256(payload).digest()
    blob = struct.pack(">I", len(payload)) + digest + payload
    bits = np.unpackbits(np.frombuffer(blob, dtype=np.uint8))

    # إخفاء البتات في الـ LSB لقنوات RGB (NumPy بدل حلقات for)
    flat = rgb.reshape(-1).copy()
    flat[: bits.size] = (flat[: bits.size] & 0xFE) | bits
    stego_rgb = flat.reshape(rgb.shape)

    # قياس الجودة
    mse, psnr = _mse_psnr(rgb, stego_rgb)

    # الحفظ دايماً PNG (Lossless)، ونحافظ على قناة ألفا لو موجودة
    out = stego_rgb if alpha is None else np.dstack([stego_rgb, alpha])
    buffer = io.BytesIO()
    Image.fromarray(out).save(buffer, format="PNG")

    return {
        "stego_png_bytes": buffer.getvalue(),
        "psnr": psnr,
        "mse": mse,
        "sha256": digest.hex(),
    }


def extract_payload(stego_image_bytes: bytes) -> dict:
    """Returns {"payload": bytes, "sha256": str, "integrity_valid": bool}."""
    img = _open_lossless_image(stego_image_bytes)
    rgb, _ = _to_rgb_array(img)
    flat = rgb.reshape(-1)

    header_bits = HEADER_SIZE * 8
    if flat.size < header_bits:
        raise ValueError("الصورة أصغر من إنها تحتوي على بيانات مخفية.")

    # قراءة الـ Header
    header = np.packbits(flat[:header_bits] & 1).tobytes()
    (length,) = struct.unpack(">I", header[:LEN_FIELD_SIZE])
    stored_digest = header[LEN_FIELD_SIZE:]

    max_bytes = flat.size // 8 - HEADER_SIZE
    if length == 0 or length > max_bytes:
        raise ValueError(
            "مفيش بيانات مخفية صالحة في الصورة دي "
            "(الصورة مش مُنتجة بالأداة دي، أو اتعدّلت/اتضغطت بعد الإخفاء)."
        )

    # قراءة الحزمة نفسها
    payload_bits = flat[header_bits: header_bits + length * 8] & 1
    payload = np.packbits(payload_bits).tobytes()

    # التحقق من السلامة
    computed_digest = hashlib.sha256(payload).digest()
    return {
        "payload": payload,
        "sha256": computed_digest.hex(),
        "integrity_valid": hmac.compare_digest(computed_digest, stored_digest),
    }


# =========================================================================== #
# الاختبارات الذاتية (Self-tests)
# بتشتغل بـ:  python lsb_stego.py     أو:  pytest lsb_stego.py -v
# =========================================================================== #
def _make_image_bytes(width, height, fmt="PNG", mode="RGB", seed=0, fill=None) -> bytes:
    """يولّد صورة عشوائية (أو بلون ثابت لو fill متحدد) بالصيغة المطلوبة."""
    channels = len(mode)
    if fill is None:
        rng = np.random.default_rng(seed)
        pixels = rng.integers(0, 256, (height, width, channels), dtype=np.uint8)
    else:
        pixels = np.full((height, width, channels), fill, dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format=fmt)
    return buffer.getvalue()


def _expect_value_error(func, *args) -> str:
    try:
        func(*args)
    except ValueError as exc:
        return str(exc)
    raise AssertionError("كان متوقع ValueError بس ما حصلش")


def test_roundtrip_png():
    cover = _make_image_bytes(100, 100, "PNG")
    secret = b"Hello, this is a secret message!" * 10
    result = embed_payload(cover, secret)
    out = extract_payload(result["stego_png_bytes"])
    assert out["payload"] == secret
    assert out["integrity_valid"] is True
    assert out["sha256"] == result["sha256"] == hashlib.sha256(secret).hexdigest()
    assert Image.open(io.BytesIO(result["stego_png_bytes"])).format == "PNG"


def test_roundtrip_bmp_input():
    cover = _make_image_bytes(80, 80, "BMP")
    secret = bytes(range(256)) * 3  # بيانات ثنائية فيها كل القيم
    result = embed_payload(cover, secret)
    assert extract_payload(result["stego_png_bytes"])["payload"] == secret


def test_psnr_above_40_even_at_full_capacity():
    cover = _make_image_bytes(100, 100, "PNG")
    cap = check_image_capacity(cover, 0)["max_bytes"]
    secret = np.random.default_rng(1).integers(0, 256, cap, dtype=np.uint8).tobytes()
    result = embed_payload(cover, secret)  # أسوأ حالة: السعة كاملة
    assert result["mse"] > 0
    assert result["psnr"] > PSNR_TARGET_DB, f"PSNR = {result['psnr']:.2f} dB"
    assert extract_payload(result["stego_png_bytes"])["payload"] == secret


def test_capacity_formula_and_fits():
    cover = _make_image_bytes(100, 100, "PNG")
    expected_max = (100 * 100 * 3) // 8 - 36
    ok = check_image_capacity(cover, 100)
    assert ok == {"fits": True, "max_bytes": expected_max, "required_bytes": 100}
    too_big = check_image_capacity(cover, expected_max + 1)
    assert too_big["fits"] is False


def test_small_image_rejected_with_clear_message():
    tiny = _make_image_bytes(10, 10, "PNG")
    message = _expect_value_error(embed_payload, tiny, b"x" * 100)
    assert "صغيرة" in message


def test_lossy_formats_rejected():
    jpeg = _make_image_bytes(100, 100, "JPEG")
    assert "JPEG" in _expect_value_error(embed_payload, jpeg, b"secret")
    assert "JPEG" in _expect_value_error(check_image_capacity, jpeg, 10)
    webp = _make_image_bytes(100, 100, "WEBP")
    assert "WEBP" in _expect_value_error(embed_payload, webp, b"secret")


def test_tampering_is_detected():
    cover = _make_image_bytes(100, 100, "PNG")
    stego = embed_payload(cover, b"important data 123")["stego_png_bytes"]
    arr = np.array(Image.open(io.BytesIO(stego)).convert("RGB"), dtype=np.uint8)
    flat = arr.reshape(-1)
    flat[HEADER_SIZE * 8 + 3] ^= 1  # قلب بت واحد داخل منطقة الحزمة
    buffer = io.BytesIO()
    Image.fromarray(flat.reshape(arr.shape)).save(buffer, format="PNG")
    out = extract_payload(buffer.getvalue())
    assert out["integrity_valid"] is False


def test_clean_image_has_no_payload():
    blank = _make_image_bytes(50, 50, "PNG", fill=0)
    _expect_value_error(extract_payload, blank)


def test_rgba_alpha_channel_preserved():
    cover = _make_image_bytes(64, 64, "PNG", mode="RGBA", seed=7)
    secret = b"alpha test"
    result = embed_payload(cover, secret)
    before = np.array(Image.open(io.BytesIO(cover)).convert("RGBA"))
    after = np.array(Image.open(io.BytesIO(result["stego_png_bytes"])).convert("RGBA"))
    assert np.array_equal(before[..., 3], after[..., 3])
    assert extract_payload(result["stego_png_bytes"])["payload"] == secret


def _run_self_tests() -> int:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, func in tests:
        try:
            func()
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")

    # عرض توضيحي صغير
    cover = _make_image_bytes(200, 200, "PNG")
    secret = b"Demo payload for LSB steganography"
    cap = check_image_capacity(cover, len(secret))
    res = embed_payload(cover, secret)
    out = extract_payload(res["stego_png_bytes"])
    print("\n--- Demo (200x200 PNG) ---")
    print(f"Capacity   : {cap}")
    print(f"MSE        : {res['mse']:.6f}")
    print(f"PSNR       : {res['psnr']:.2f} dB (target > {PSNR_TARGET_DB:.0f})")
    print(f"SHA-256    : {res['sha256']}")
    print(f"Integrity  : {out['integrity_valid']}  | payload match: {out['payload'] == secret}")

    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_self_tests())
