import os

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


_KEY_SIZE_BYTES = 32
_NONCE_SIZE_BYTES = 12
_TAG_SIZE_BYTES = 16


def _validate_key(key: bytes) -> None:
    if not isinstance(key, bytes) or len(key) != _KEY_SIZE_BYTES:
        raise ValueError("key must be exactly 32 bytes")


def encrypt_data(plaintext: bytes, key: bytes) -> dict[str, bytes]:
    """Encrypt bytes with AES-256-GCM and return ciphertext, nonce, and tag."""
    _validate_key(key)
    if not isinstance(plaintext, bytes):
        raise TypeError("plaintext must be bytes")

    nonce = os.urandom(_NONCE_SIZE_BYTES)
    ciphertext_and_tag = AESGCM(key).encrypt(nonce, plaintext, None)

    return {
        "ciphertext": ciphertext_and_tag[:-_TAG_SIZE_BYTES],
        "nonce": nonce,
        "tag": ciphertext_and_tag[-_TAG_SIZE_BYTES:],
    }


def decrypt_data(
    ciphertext: bytes,
    tag: bytes,
    nonce: bytes,
    key: bytes,
) -> bytes:
    """Authenticate and decrypt AES-256-GCM ciphertext."""
    _validate_key(key)
    if not isinstance(ciphertext, bytes):
        raise TypeError("ciphertext must be bytes")
    if not isinstance(tag, bytes):
        raise TypeError("tag must be bytes")
    if len(tag) != _TAG_SIZE_BYTES:
        raise ValueError("tag must be exactly 16 bytes")
    if not isinstance(nonce, bytes):
        raise TypeError("nonce must be bytes")
    if len(nonce) != _NONCE_SIZE_BYTES:
        raise ValueError("nonce must be exactly 12 bytes")

    try:
        return AESGCM(key).decrypt(nonce, ciphertext + tag, None)
    except InvalidTag:
        raise ValueError("Decryption failed: Integrity check failed") from None

# --- Contract used by modules/hybrid_crypto/hybrid_engine.py (adds AAD support) -------------
def encrypt_aes_gcm(plaintext: bytes, key: bytes, aad: bytes = b"") -> dict[str, bytes]:
    """AES-256-GCM with associated data. Returns {"nonce", "ciphertext", "tag"}."""
    _validate_key(key)
    if not isinstance(plaintext, bytes):
        raise TypeError("plaintext must be bytes")
    nonce = os.urandom(_NONCE_SIZE_BYTES)
    sealed = AESGCM(key).encrypt(nonce, plaintext, bytes(aad))
    return {"nonce": nonce, "ciphertext": sealed[:-_TAG_SIZE_BYTES], "tag": sealed[-_TAG_SIZE_BYTES:]}


def decrypt_aes_gcm(ciphertext: bytes, key: bytes, nonce: bytes, tag: bytes, aad: bytes = b"") -> bytes:
    """Authenticate + decrypt. Raises ValueError on any integrity failure."""
    _validate_key(key)
    if not (isinstance(ciphertext, bytes) and isinstance(nonce, bytes) and isinstance(tag, bytes)):
        raise TypeError("ciphertext, nonce and tag must be bytes")
    if len(nonce) != _NONCE_SIZE_BYTES or len(tag) != _TAG_SIZE_BYTES:
        raise ValueError("bad nonce or tag length")
    try:
        return AESGCM(key).decrypt(nonce, ciphertext + tag, bytes(aad))
    except InvalidTag:
        raise ValueError("Decryption failed: Integrity check failed") from None
