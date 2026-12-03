"""Binary wire format for hybrid_engine packages (so they can go straight into lsb_stego).

    [4B "NCR2"][1B mode_id][16B salt][12B nonce][16B tag]
    [2B len(rsa_wrapped)][rsa_wrapped][2B len(mlkem_ct)][mlkem_ct][ciphertext...]
"""
from __future__ import annotations

import struct

from .hybrid_engine import (
    CONTEXT_PREFIX, MODE_AES_ONLY, MODE_PQC_HYBRID, MODE_RSA_HYBRID,
    PACKAGE_VERSION, HybridCryptoError,
)

MAGIC = b"NCR2"
_MODE_IDS = {MODE_AES_ONLY: 1, MODE_RSA_HYBRID: 2, MODE_PQC_HYBRID: 3}
_MODE_NAMES = {v: k for k, v in _MODE_IDS.items()}
_ALGORITHMS = {
    MODE_AES_ONLY: (None, None),
    MODE_RSA_HYBRID: ("RSA-2048-OAEP-SHA256", None),
    MODE_PQC_HYBRID: ("RSA-2048-OAEP-SHA256", "ML-KEM-768"),
}


def package_to_bytes(package: dict) -> bytes:
    mode = package["mode"]
    rsa_w = package["rsa_wrapped_secret"] or b""
    kem_ct = package["mlkem_ciphertext"] or b""
    return (MAGIC + bytes([_MODE_IDS[mode]]) + package["hkdf_salt"] + package["nonce"] + package["auth_tag"]
            + struct.pack(">H", len(rsa_w)) + rsa_w + struct.pack(">H", len(kem_ct)) + kem_ct
            + package["ciphertext"])


def package_from_bytes(blob: bytes) -> dict:
    try:
        if blob[:4] != MAGIC:
            raise ValueError
        mode = _MODE_NAMES[blob[4]]
        salt, nonce, tag = blob[5:21], blob[21:33], blob[33:49]
        (n_rsa,) = struct.unpack(">H", blob[49:51]); pos = 51
        rsa_w = blob[pos:pos + n_rsa]; pos += n_rsa
        (n_kem,) = struct.unpack(">H", blob[pos:pos + 2]); pos += 2
        kem_ct = blob[pos:pos + n_kem]; pos += n_kem
        if len(rsa_w) != n_rsa or len(kem_ct) != n_kem:
            raise ValueError
    except (ValueError, KeyError, IndexError, struct.error):
        raise HybridCryptoError("Malformed package.") from None
    classical, pqc = _ALGORITHMS[mode]
    return {
        "version": PACKAGE_VERSION, "package_id": None, "mode": mode,
        "algorithms": {"symmetric": "AES-256-GCM", "classical_kem": classical, "pqc_kem": pqc, "kdf": "HKDF-SHA256"},
        "hkdf_salt": salt, "context_info": f"{CONTEXT_PREFIX}{mode}",
        "rsa_wrapped_secret": rsa_w or None, "mlkem_ciphertext": kem_ct or None,
        "nonce": nonce, "auth_tag": tag, "ciphertext": blob[pos:],
    }
