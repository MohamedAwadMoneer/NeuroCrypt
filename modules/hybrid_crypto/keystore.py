"""Persist server keys across restarts (server.py currently regenerates them at import time,
which makes every RSA/PQC package undecryptable after a restart).

DEV-GRADE: files with 0600 permissions. For real use, protect the directory with the OS /
a KMS, or encrypt the private files under a key from an environment variable.
"""
from __future__ import annotations

import os
from pathlib import Path

from modules.post_quantum.mlkem_768 import generate_mlkem_keys
from modules.rsa_crypto.rsa_oaep import generate_rsa_keys

_FILES = ("rsa_public.pem", "rsa_private.pem", "mlkem_public.bin", "mlkem_private.bin")


def _write_private(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def load_or_create_keys(directory: str | os.PathLike = "keys") -> dict[str, bytes]:
    """Return {"rsa_pub","rsa_priv","mlkem_pub","mlkem_priv"}; generate them on first run."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    if not all((folder / name).is_file() for name in _FILES):
        rsa_pub, rsa_priv = generate_rsa_keys()
        kem_pub, kem_priv = generate_mlkem_keys()
        (folder / "rsa_public.pem").write_bytes(rsa_pub)
        (folder / "mlkem_public.bin").write_bytes(kem_pub)
        _write_private(folder / "rsa_private.pem", rsa_priv)
        _write_private(folder / "mlkem_private.bin", kem_priv)
    return {
        "rsa_pub": (folder / "rsa_public.pem").read_bytes(),
        "rsa_priv": (folder / "rsa_private.pem").read_bytes(),
        "mlkem_pub": (folder / "mlkem_public.bin").read_bytes(),
        "mlkem_priv": (folder / "mlkem_private.bin").read_bytes(),
    }
