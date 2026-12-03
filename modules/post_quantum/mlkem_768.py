"""
NeuroCrypt - Member 5: Post-Quantum Cryptography (ML-KEM-768, NIST FIPS 203)

Contract (bytes in / bytes out only):
    generate_mlkem_keys()                       -> (public_key_1184B, private_key_bytes)
    encapsulate_mlkem(public_key)               -> (ciphertext_1088B, shared_secret_32B)
    decapsulate_mlkem(ciphertext, private_key)  -> shared_secret_32B

Backends: cryptography >= 48.0.0 (MLKEM768PrivateKey), fallback: kyber-py.
Wrong key / tampered ciphertext triggers implicit rejection (FIPS 203): a different
random-looking secret is returned, so the GCM tag check fails later (Fail-Closed).
"""

import time

PUBLIC_KEY_SIZE = 1184
CIPHERTEXT_SIZE = 1088
SHARED_SECRET_SIZE = 32

try:
    from cryptography.hazmat.primitives.asymmetric.mlkem import (
        MLKEM768PrivateKey, MLKEM768PublicKey,
    )
    _BACKEND = "cryptography"
except ImportError:
    from kyber_py.ml_kem import ML_KEM_768
    _BACKEND = "kyber-py"


def _check_bytes(value, name: str, size: int) -> bytes:
    if isinstance(value, (bytearray, memoryview)):
        value = bytes(value)
    if not isinstance(value, bytes):
        raise TypeError(f"{name} must be bytes, got {type(value).__name__}.")
    if len(value) != size:
        raise ValueError(f"Invalid {name} length: {len(value)} bytes (expected {size}).")
    return value


def generate_mlkem_keys() -> tuple[bytes, bytes]:
    """Returns (public_key_1184B, private_key_bytes)."""
    if _BACKEND == "cryptography":
        private = MLKEM768PrivateKey.generate()
        return private.public_key().public_bytes_raw(), private.private_bytes_raw()
    return ML_KEM_768.keygen()


def encapsulate_mlkem(public_key: bytes) -> tuple[bytes, bytes]:
    """Returns (ciphertext_1088B, shared_secret_32B)."""
    public_key = _check_bytes(public_key, "public_key", PUBLIC_KEY_SIZE)
    if _BACKEND == "cryptography":
        shared_secret, ciphertext = MLKEM768PublicKey.from_public_bytes(public_key).encapsulate()
    else:
        shared_secret, ciphertext = ML_KEM_768.encaps(public_key)
    return ciphertext, shared_secret


def decapsulate_mlkem(ciphertext: bytes, private_key: bytes) -> bytes:
    """Recovers shared_secret_32B. Wrong key/tampered CT triggers implicit rejection."""
    ciphertext = _check_bytes(ciphertext, "ciphertext", CIPHERTEXT_SIZE)
    if not isinstance(private_key, (bytes, bytearray, memoryview)):
        raise TypeError(f"private_key must be bytes, got {type(private_key).__name__}.")
    private_key = bytes(private_key)
    if _BACKEND == "cryptography":
        return MLKEM768PrivateKey.from_seed_bytes(private_key).decapsulate(ciphertext)
    return ML_KEM_768.decaps(private_key, ciphertext)


def benchmark_mlkem(iterations: int = 100) -> dict[str, float]:
    """Mean time in milliseconds for KeyGen, Encap and Decap (time.perf_counter)."""
    public_key, private_key = generate_mlkem_keys()
    ciphertext, _ = encapsulate_mlkem(public_key)
    jobs = {
        "KeyGen": generate_mlkem_keys,
        "Encap": lambda: encapsulate_mlkem(public_key),
        "Decap": lambda: decapsulate_mlkem(ciphertext, private_key),
    }
    results = {}
    for name, job in jobs.items():
        start = time.perf_counter()
        for _ in range(iterations):
            job()
        results[name] = (time.perf_counter() - start) * 1000 / iterations
    return results


if __name__ == "__main__":
    print(f"Backend: {_BACKEND}")
    for op, ms in benchmark_mlkem().items():
        print(f"{op}: {ms:.4f} ms")
