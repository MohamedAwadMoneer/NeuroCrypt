"""
modules/rsa_crypto/rsa_oaep.py
==============================
Member 4 - RSA-2048 / OAEP (classical asymmetric layer)

RSA-OAEP (SHA-256 for both the hash and MGF1) is used ONLY to wrap a short random
secret (32 bytes). It must never be used to encrypt files or large messages; bulk
data is protected by AES (see ``hybrid_engine.py``).

Public API
----------
    generate_rsa_keys()                      -> (public_pem, private_pem)
    wrap_secret_rsa(secret, public_pem)      -> wrapped secret (256 bytes for RSA-2048)
    unwrap_secret_rsa(wrapped, private_pem)  -> original secret (32 bytes)

Notes
-----
* Keys are exchanged as PEM-encoded ``bytes``:
  public key  -> SubjectPublicKeyInfo ("BEGIN PUBLIC KEY")
  private key -> PKCS#8, UNENCRYPTED ("BEGIN PRIVATE KEY"). The caller (backend) is
  responsible for storing the private key securely.
* Every failure on the decryption path raises the same generic ``RSAOAEPError`` so the
  error text cannot be used as a padding oracle.

Run the self-tests
------------------
    python rsa_oaep.py
    pytest rsa_oaep.py -v

Requirements
------------
    pip install cryptography
"""

from __future__ import annotations

import functools
import os

from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

__all__ = [
    "RSA_KEY_SIZE",
    "SECRET_SIZE",
    "RSAOAEPError",
    "generate_rsa_keys",
    "wrap_secret_rsa",
    "unwrap_secret_rsa",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
RSA_KEY_SIZE = 2048          # bits (minimum accepted key size as well)
RSA_PUBLIC_EXPONENT = 65537
SECRET_SIZE = 32             # bytes - the only secret length this module wraps


class RSAOAEPError(ValueError):
    """Raised for invalid keys, invalid inputs, or any RSA-OAEP failure."""


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _as_bytes(value, name: str) -> bytes:
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise TypeError(f"{name} must be bytes, got {type(value).__name__}")
    return bytes(value)


def _oaep_padding() -> padding.OAEP:
    """OAEP with SHA-256 as the hash and MGF1(SHA-256) as the mask function."""
    return padding.OAEP(
        mgf=padding.MGF1(algorithm=hashes.SHA256()),
        algorithm=hashes.SHA256(),
        label=None,
    )


def _load_public_key(public_pem) -> rsa.RSAPublicKey:
    pem = _as_bytes(public_pem, "public_pem")
    try:
        key = serialization.load_pem_public_key(pem)
    except (ValueError, TypeError, UnsupportedAlgorithm):
        raise RSAOAEPError("Invalid public key: expected a PEM-encoded RSA public key.") from None
    if not isinstance(key, rsa.RSAPublicKey):
        raise RSAOAEPError("Invalid public key: the key is not an RSA key.")
    if key.key_size < RSA_KEY_SIZE:
        raise RSAOAEPError(
            f"RSA key is too small ({key.key_size} bits); at least {RSA_KEY_SIZE} bits are required."
        )
    return key


def _load_private_key(private_pem) -> rsa.RSAPrivateKey:
    pem = _as_bytes(private_pem, "private_pem")
    try:
        key = serialization.load_pem_private_key(pem, password=None)
    except (ValueError, TypeError, UnsupportedAlgorithm):
        raise RSAOAEPError(
            "Invalid private key: expected an unencrypted PEM-encoded RSA private key."
        ) from None
    if not isinstance(key, rsa.RSAPrivateKey):
        raise RSAOAEPError("Invalid private key: the key is not an RSA key.")
    if key.key_size < RSA_KEY_SIZE:
        raise RSAOAEPError(
            f"RSA key is too small ({key.key_size} bits); at least {RSA_KEY_SIZE} bits are required."
        )
    return key


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def generate_rsa_keys() -> tuple[bytes, bytes]:
    """Generate an RSA-2048 key pair. Returns ``(public_pem, private_pem)``."""
    private_key = rsa.generate_private_key(
        public_exponent=RSA_PUBLIC_EXPONENT,
        key_size=RSA_KEY_SIZE,
    )
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return public_pem, private_pem


def wrap_secret_rsa(secret: bytes, public_pem: bytes) -> bytes:
    """
    Encrypt a 32-byte secret with RSA-OAEP (SHA-256 / MGF1-SHA-256).

    Raises ``RSAOAEPError`` if the secret is not exactly 32 bytes or the key is invalid.
    """
    secret = _as_bytes(secret, "secret")
    if len(secret) != SECRET_SIZE:
        raise RSAOAEPError(
            f"RSA-OAEP only wraps {SECRET_SIZE}-byte secrets (got {len(secret)} bytes). "
            "Encrypt large data with AES instead."
        )
    public_key = _load_public_key(public_pem)
    return public_key.encrypt(secret, _oaep_padding())


def unwrap_secret_rsa(wrapped: bytes, private_pem: bytes) -> bytes:
    """
    Decrypt a secret wrapped by ``wrap_secret_rsa``.

    Raises ``RSAOAEPError`` (with a deliberately generic message) on any failure:
    wrong key, corrupted ciphertext, wrong length, or unexpected secret size.
    """
    wrapped = _as_bytes(wrapped, "wrapped")
    private_key = _load_private_key(private_pem)
    try:
        secret = private_key.decrypt(wrapped, _oaep_padding())
    except ValueError:
        raise RSAOAEPError("RSA-OAEP decryption failed.") from None
    if len(secret) != SECRET_SIZE:
        raise RSAOAEPError("RSA-OAEP decryption failed.")
    return secret


# =========================================================================== #
# Self-tests
# Run with:  python rsa_oaep.py      or:      pytest rsa_oaep.py -v
# =========================================================================== #
@functools.lru_cache(maxsize=None)
def _keypair(index: int) -> tuple[bytes, bytes]:
    """Cached key pairs so the tests do not regenerate RSA keys repeatedly."""
    return generate_rsa_keys()


def _expect_error(exc_type, func, *args, **kwargs) -> Exception:
    try:
        func(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"Expected {exc_type.__name__} but no exception was raised")


def test_generate_keys_returns_2048_bit_pem():
    public_pem, private_pem = _keypair(0)
    assert isinstance(public_pem, bytes) and isinstance(private_pem, bytes)
    assert public_pem.startswith(b"-----BEGIN PUBLIC KEY-----")
    assert private_pem.startswith(b"-----BEGIN PRIVATE KEY-----")
    assert serialization.load_pem_public_key(public_pem).key_size == 2048
    assert serialization.load_pem_private_key(private_pem, password=None).key_size == 2048


def test_generated_key_pairs_are_unique():
    assert _keypair(0)[0] != _keypair(1)[0]
    assert _keypair(0)[1] != _keypair(1)[1]


def test_wrap_unwrap_roundtrip():
    public_pem, private_pem = _keypair(0)
    secret = os.urandom(32)
    wrapped = wrap_secret_rsa(secret, public_pem)
    assert unwrap_secret_rsa(wrapped, private_pem) == secret


def test_wrapped_secret_length_equals_key_size():
    public_pem, _ = _keypair(0)
    assert len(wrap_secret_rsa(os.urandom(32), public_pem)) == 256


def test_oaep_is_randomized():
    public_pem, private_pem = _keypair(0)
    secret = os.urandom(32)
    first = wrap_secret_rsa(secret, public_pem)
    second = wrap_secret_rsa(secret, public_pem)
    assert first != second
    assert unwrap_secret_rsa(first, private_pem) == unwrap_secret_rsa(second, private_pem) == secret


def test_uses_oaep_with_sha256_parameters():
    public_pem, private_pem = _keypair(0)
    secret = os.urandom(32)
    wrapped = wrap_secret_rsa(secret, public_pem)
    key = serialization.load_pem_private_key(private_pem, password=None)
    assert key.decrypt(wrapped, _oaep_padding()) == secret
    sha1_oaep = padding.OAEP(mgf=padding.MGF1(hashes.SHA1()), algorithm=hashes.SHA1(), label=None)
    _expect_error(ValueError, key.decrypt, wrapped, sha1_oaep)


def test_wrong_private_key_fails():
    public_pem, _ = _keypair(0)
    _, other_private_pem = _keypair(1)
    wrapped = wrap_secret_rsa(os.urandom(32), public_pem)
    _expect_error(RSAOAEPError, unwrap_secret_rsa, wrapped, other_private_pem)


def test_tampered_wrapped_secret_fails():
    public_pem, private_pem = _keypair(0)
    wrapped = bytearray(wrap_secret_rsa(os.urandom(32), public_pem))
    wrapped[10] ^= 0x01
    _expect_error(RSAOAEPError, unwrap_secret_rsa, bytes(wrapped), private_pem)


def test_wrong_length_wrapped_secret_fails():
    public_pem, private_pem = _keypair(0)
    wrapped = wrap_secret_rsa(os.urandom(32), public_pem)
    _expect_error(RSAOAEPError, unwrap_secret_rsa, wrapped[:-1], private_pem)
    _expect_error(RSAOAEPError, unwrap_secret_rsa, b"", private_pem)


def test_secret_must_be_exactly_32_bytes():
    public_pem, _ = _keypair(0)
    for size in (0, 1, 31, 33, 64, 190):
        _expect_error(RSAOAEPError, wrap_secret_rsa, os.urandom(size), public_pem)


def test_weak_rsa_key_is_rejected():
    weak = rsa.generate_private_key(public_exponent=65537, key_size=1024)
    weak_public = weak.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    weak_private = weak.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    _expect_error(RSAOAEPError, wrap_secret_rsa, os.urandom(32), weak_public)
    _expect_error(RSAOAEPError, unwrap_secret_rsa, os.urandom(128), weak_private)


def test_invalid_pem_is_rejected():
    _expect_error(RSAOAEPError, wrap_secret_rsa, os.urandom(32), b"this is not a PEM key")
    _expect_error(RSAOAEPError, unwrap_secret_rsa, os.urandom(256), b"this is not a PEM key")


def test_public_key_cannot_be_used_as_private_key():
    public_pem, _ = _keypair(0)
    _expect_error(RSAOAEPError, unwrap_secret_rsa, os.urandom(256), public_pem)


def test_non_bytes_inputs_raise_type_error():
    public_pem, private_pem = _keypair(0)
    _expect_error(TypeError, wrap_secret_rsa, "not-bytes", public_pem)
    _expect_error(TypeError, wrap_secret_rsa, os.urandom(32), "not-bytes")
    _expect_error(TypeError, unwrap_secret_rsa, "not-bytes", private_pem)
    _expect_error(TypeError, unwrap_secret_rsa, os.urandom(256), 12345)


def _run_self_tests() -> int:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    print("Running rsa_oaep self-tests\n")
    failed = 0
    for name, func in tests:
        try:
            func()
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")

    public_pem, private_pem = _keypair(0)
    secret = os.urandom(32)
    wrapped = wrap_secret_rsa(secret, public_pem)
    print("\n--- Demo ---")
    print(f"Public key PEM   : {len(public_pem)} bytes")
    print(f"Private key PEM  : {len(private_pem)} bytes")
    print(f"Secret           : {len(secret)} bytes")
    print(f"Wrapped secret   : {len(wrapped)} bytes")
    print(f"Round trip OK    : {unwrap_secret_rsa(wrapped, private_pem) == secret}")

    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_self_tests())
