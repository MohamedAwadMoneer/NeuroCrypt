import io
import os

import pytest

from modules.decision_engine.decision import select_security_mode
from modules.hybrid_crypto import hybrid_engine as H
from modules.hybrid_crypto.keystore import load_or_create_keys
from modules.hybrid_crypto.wire import package_from_bytes, package_to_bytes
from modules.sensitivity_analyzer.analyzer import analyze_sensitivity

SAMPLES = {
    "AES_ONLY": "Thanks for your help yesterday, much appreciated.",
    "RSA_HYBRID": "Send the fictional agenda to qa@example.test.",
    "PQC_HYBRID": "password=Fake-Demo-Secret-123",
}


@pytest.fixture(scope="module")
def keys(tmp_path_factory):
    return load_or_create_keys(tmp_path_factory.mktemp("keys"))


def _enc_kwargs(mode, k, sym):
    return {"AES_ONLY": dict(symmetric_key=sym), "RSA_HYBRID": dict(rsa_pub=k["rsa_pub"]),
            "PQC_HYBRID": dict(rsa_pub=k["rsa_pub"], mlkem_pub=k["mlkem_pub"])}[mode]


def _dec_kwargs(mode, k, sym):
    return {"AES_ONLY": dict(symmetric_key=sym), "RSA_HYBRID": dict(rsa_priv=k["rsa_priv"]),
            "PQC_HYBRID": dict(rsa_priv=k["rsa_priv"], mlkem_priv=k["mlkem_priv"])}[mode]


@pytest.mark.parametrize("expected_mode,text", SAMPLES.items())
def test_pipeline_routes_and_round_trips(keys, expected_mode, text):
    sym = os.urandom(32)
    decision = select_security_mode(analyze_sensitivity(text))
    mode = decision["security_mode"]
    assert mode == expected_mode
    blob = package_to_bytes(H.hybrid_encrypt(text.encode(), mode, **_enc_kwargs(mode, keys, sym)))
    out = H.hybrid_decrypt(package_from_bytes(blob), expected_mode=mode, **_dec_kwargs(mode, keys, sym))
    assert out == text.encode()


def test_real_backends_are_wired():
    assert H._encrypt_aes.__module__ == "modules.symmetric_crypto.aes_gcm"
    assert H._encapsulate_mlkem.__module__ == "modules.post_quantum.mlkem_768"


def test_every_bit_flip_in_wire_blob_is_rejected(keys):
    blob = package_to_bytes(H.hybrid_encrypt(b"hello", "RSA_HYBRID", rsa_pub=keys["rsa_pub"]))
    for index in range(len(blob)):
        tampered = bytearray(blob)
        tampered[index] ^= 0x01
        with pytest.raises(H.HybridCryptoError):
            H.hybrid_decrypt(
                package_from_bytes(bytes(tampered)),
                rsa_priv=keys["rsa_priv"],
                expected_mode="RSA_HYBRID",
            )


def test_downgrade_is_blocked_by_expected_mode(keys):
    blob = package_to_bytes(H.hybrid_encrypt(b"x", "RSA_HYBRID", rsa_pub=keys["rsa_pub"]))
    with pytest.raises(H.HybridCryptoError):
        H.hybrid_decrypt(package_from_bytes(blob), rsa_priv=keys["rsa_priv"], expected_mode="PQC_HYBRID")


def test_keystore_is_stable_across_restarts(tmp_path):
    first, second = load_or_create_keys(tmp_path), load_or_create_keys(tmp_path)
    assert first == second


def test_stego_round_trip(keys):
    PIL = pytest.importorskip("PIL.Image")
    from modules.steganography.lsb_stego import embed_payload, extract_payload

    buffer = io.BytesIO()
    PIL.effect_noise((900, 900), 40).convert("RGB").save(buffer, "PNG")
    pkg = H.hybrid_encrypt(b"top secret", "PQC_HYBRID", rsa_pub=keys["rsa_pub"], mlkem_pub=keys["mlkem_pub"])
    stego = embed_payload(buffer.getvalue(), package_to_bytes(pkg))
    extracted = extract_payload(stego["stego_png_bytes"])
    assert extracted["integrity_valid"]
    plaintext = H.hybrid_decrypt(package_from_bytes(extracted["payload"]),
                                 rsa_priv=keys["rsa_priv"], mlkem_priv=keys["mlkem_priv"],
                                 expected_mode="PQC_HYBRID")
    assert plaintext == b"top secret"
