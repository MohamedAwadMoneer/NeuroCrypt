"""pytest for Member 5 (ML-KEM-768). Run: pytest tests/test_mlkem.py"""

import pytest

from modules.post_quantum.mlkem_768 import (
    benchmark_mlkem, decapsulate_mlkem, encapsulate_mlkem, generate_mlkem_keys,
)


@pytest.fixture(scope="module")
def keys():
    return generate_mlkem_keys()


def test_standard_sizes(keys):
    public_key, _ = keys
    ciphertext, shared_secret = encapsulate_mlkem(public_key)
    assert len(public_key) == 1184
    assert len(ciphertext) == 1088
    assert len(shared_secret) == 32


def test_shared_secret_matches_100_percent(keys):
    public_key, private_key = keys
    for _ in range(100):
        ciphertext, shared_secret = encapsulate_mlkem(public_key)
        assert decapsulate_mlkem(ciphertext, private_key) == shared_secret


def test_tampered_ciphertext_changes_secret(keys):
    public_key, private_key = keys
    ciphertext, shared_secret = encapsulate_mlkem(public_key)
    for index in (0, 500, len(ciphertext) - 1):
        tampered = bytearray(ciphertext)
        tampered[index] ^= 0x01
        assert decapsulate_mlkem(bytes(tampered), private_key) != shared_secret


def test_wrong_private_key_changes_secret(keys):
    public_key, _ = keys
    _, other_private_key = generate_mlkem_keys()
    ciphertext, shared_secret = encapsulate_mlkem(public_key)
    assert decapsulate_mlkem(ciphertext, other_private_key) != shared_secret


def test_invalid_lengths_rejected(keys):
    with pytest.raises(ValueError):
        encapsulate_mlkem(b"short")
    with pytest.raises(ValueError):
        decapsulate_mlkem(b"short", keys[1])


def test_timing_benchmark():
    results = benchmark_mlkem(5)
    assert set(results) == {"KeyGen", "Encap", "Decap"}
    assert all(ms > 0 for ms in results.values())
