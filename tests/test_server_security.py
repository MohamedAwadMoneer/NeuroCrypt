import base64
import hashlib
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import server


_API_TOKEN = "test-api-token-with-at-least-32-bytes"
_OTHER_API_TOKEN = "second-test-token-with-at-least-32-bytes"
_ADMIN_API_TOKEN = "admin-test-token-with-at-least-32-bytes"
_AUTH_HEADERS = {"Authorization": f"Bearer {_API_TOKEN}"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv(
        server.API_TOKENS_ENV,
        json.dumps(
            {
                "test-owner": _API_TOKEN,
                "other-owner": _OTHER_API_TOKEN,
                "admin": _ADMIN_API_TOKEN,
            }
        ),
    )
    monkeypatch.setenv(server.MASTER_KEY_ENV, "test-master-key-with-at-least-32-bytes")
    monkeypatch.setattr(server, "DB_FILE", str(tmp_path / "test.db"))
    server.init_db()
    with TestClient(server.app) as test_client:
        yield test_client


def test_encrypt_routes_using_decision_security_mode(client, monkeypatch):
    observed = {}
    monkeypatch.setattr(
        server,
        "analyze_sensitivity",
        lambda text: {"sensitivity_level": "HIGH", "is_fallback": False},
    )
    monkeypatch.setattr(
        server,
        "select_security_mode",
        lambda analysis: {
            "security_mode": "PQC_HYBRID",
            "reason": "test decision",
            "is_fallback": False,
        },
    )

    def fake_hybrid_encrypt(plaintext, mode, **kwargs):
        observed["mode"] = mode
        return {"mode": mode}

    monkeypatch.setattr(server.H, "hybrid_encrypt", fake_hybrid_encrypt)
    monkeypatch.setattr(server, "package_to_bytes", lambda package: b"test-package")

    response = client.post(
        "/api/encrypt",
        data={"text": "synthetic sensitive value"},
        headers=_AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert observed["mode"] == "PQC_HYBRID"
    assert response.json()["decision"]["security_mode"] == "PQC_HYBRID"


def test_invalid_decision_mode_fails_closed_to_pqc(client, monkeypatch):
    observed = {}
    monkeypatch.setattr(server, "analyze_sensitivity", lambda text: {})
    monkeypatch.setattr(
        server,
        "select_security_mode",
        lambda analysis: {"security_mode": "UNEXPECTED"},
    )

    def fake_hybrid_encrypt(plaintext, mode, **kwargs):
        observed["mode"] = mode
        return {"mode": mode}

    monkeypatch.setattr(server.H, "hybrid_encrypt", fake_hybrid_encrypt)
    monkeypatch.setattr(server, "package_to_bytes", lambda package: b"test-package")

    response = client.post(
        "/api/encrypt",
        data={"text": "synthetic input"},
        headers=_AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert observed["mode"] == "PQC_HYBRID"
    assert response.json()["decision"]["is_fallback"] is True


def test_api_routes_require_bearer_token(client):
    response = client.post("/api/decrypt", data={"payload_b64": "AA=="})
    assert response.status_code == 401


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/security/events"),
        ("post", "/api/security/simulate-attack"),
    ],
)
def test_security_admin_routes_require_bearer_token(client, method, path):
    response = getattr(client, method)(path)
    assert response.status_code == 401


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/security/events"),
        ("post", "/api/security/simulate-attack"),
    ],
)
def test_security_admin_routes_reject_non_admin_owner(client, method, path):
    response = getattr(client, method)(path, headers=_AUTH_HEADERS)
    assert response.status_code == 403


def test_missing_api_token_configuration_fails_closed(client, monkeypatch):
    monkeypatch.delenv(server.API_TOKENS_ENV)
    response = client.post(
        "/api/decrypt",
        data={"payload_b64": "AA=="},
        headers=_AUTH_HEADERS,
    )
    assert response.status_code == 503


def test_master_key_has_no_source_default(monkeypatch):
    monkeypatch.delenv(server.MASTER_KEY_ENV, raising=False)
    with pytest.raises(RuntimeError, match=server.MASTER_KEY_ENV):
        server._database_kek()


def test_master_key_rejects_low_byte_diversity(client, monkeypatch):
    monkeypatch.setenv(server.MASTER_KEY_ENV, "a" * 32)
    with pytest.raises(RuntimeError, match="16 distinct bytes"):
        server._database_kek()


def test_database_aes_key_wrap_binds_package_and_owner(client):
    secret = server.os.urandom(32)
    package_hash = server.hashlib.sha256(b"synthetic-package").hexdigest()
    wrapped = server.encrypt_db_key(secret, package_hash, "test-owner")

    assert wrapped.startswith(server._DB_KEY_V2_PREFIX)
    assert server.decrypt_db_key(wrapped, package_hash, "test-owner") == secret
    assert server.decrypt_db_key(wrapped, package_hash, "other-owner") is None
    assert server.decrypt_db_key(
        wrapped,
        server.hashlib.sha256(b"different-package").hexdigest(),
        "test-owner",
    ) is None


def test_legacy_aes_key_is_rewrapped_once(client):
    secret = server.os.urandom(32)
    package_hash = server.hashlib.sha256(b"legacy-synthetic-package").hexdigest()
    owner_id = "test-owner"
    master_secret = server.os.environ[server.MASTER_KEY_ENV].encode("utf-8")
    legacy_kek = server.hashlib.sha256(master_secret).digest()
    nonce = server.os.urandom(12)
    ciphertext = server.AESGCM(legacy_kek).encrypt(
        nonce,
        secret,
        b"neurocrypt_db",
    )
    legacy_wrapped = base64.b64encode(nonce + ciphertext).decode("ascii")

    with server._db_connection() as conn:
        conn.execute(
            "INSERT INTO encrypted_packages "
            "(sha256, aes_key_enc, mode, owner_id) VALUES (?, ?, ?, ?)",
            (package_hash, legacy_wrapped, "AES_ONLY", owner_id),
        )

    assert server.decrypt_db_key(legacy_wrapped, package_hash, owner_id) == secret
    with server._db_connection() as conn:
        migrated_wrapped = conn.execute(
            "SELECT aes_key_enc FROM encrypted_packages WHERE sha256 = ?",
            (package_hash,),
        ).fetchone()[0]

    assert migrated_wrapped.startswith(server._DB_KEY_V2_PREFIX)
    assert migrated_wrapped != legacy_wrapped
    assert server.decrypt_db_key(migrated_wrapped, package_hash, owner_id) == secret
    with server._db_connection() as conn:
        assert conn.execute(
            "SELECT aes_key_enc FROM encrypted_packages WHERE sha256 = ?",
            (package_hash,),
        ).fetchone()[0] == migrated_wrapped


def test_aes_only_encrypt_requires_configured_master_key(client, monkeypatch):
    monkeypatch.delenv(server.MASTER_KEY_ENV)
    monkeypatch.setattr(
        server,
        "analyze_sensitivity",
        lambda text: {"sensitivity_level": "LOW", "is_fallback": False},
    )
    monkeypatch.setattr(
        server,
        "select_security_mode",
        lambda analysis: {
            "security_mode": "AES_ONLY",
            "reason": "test decision",
            "is_fallback": False,
        },
    )
    response = client.post(
        "/api/encrypt",
        data={"text": "ordinary synthetic text"},
        headers=_AUTH_HEADERS,
    )
    assert response.status_code == 503


def test_analyzer_input_size_is_enforced_by_api(client):
    response = client.post(
        "/api/encrypt",
        data={"text": "x" * (server.MAX_INPUT_CHARS + 1)},
        headers=_AUTH_HEADERS,
    )
    assert response.status_code == 413


def test_decrypt_requires_exactly_one_payload_source(client):
    response = client.post(
        "/api/decrypt",
        data={"payload_b64": "AA=="},
        files={"stego_image": ("image.png", b"not-an-image", "image/png")},
        headers=_AUTH_HEADERS,
    )
    assert response.status_code == 400


def test_request_body_size_is_bounded(client):
    body = b"x" * (server.MAX_REQUEST_BODY_BYTES + 1)
    response = client.post(
        "/api/encrypt",
        content=body,
        headers={**_AUTH_HEADERS, "Content-Type": "application/octet-stream"},
    )
    assert response.status_code == 413


def test_frontend_scripts_are_pinned_and_integrity_checked(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "/static/vendor/tailwindcss-3.4.17.js" in response.text
    assert "chart.js@4.4.7" in response.text
    assert response.text.count("integrity=") == 2
    assert "fonts.googleapis.com" not in response.text
    assert "Measured Cryptography Benchmarks (RSA-2048 vs ML-KEM-768)" in response.text


def test_security_events_are_rendered_as_text_nodes(client):
    page = client.get("/").text
    start = page.index("async function fetchSecurityEvents()")
    end = page.index("async function simulateAttack()", start)
    renderer = page[start:end]

    assert "innerHTML" not in renderer
    assert "createElement" in renderer
    assert ".textContent" in renderer


def test_crypto_benchmark_is_admin_only_and_cached_for_five_minutes(
    client,
    monkeypatch,
):
    calls = {"rsa": 0, "mlkem": 0}
    clock = {"now": 100.0}

    def fake_rsa_benchmark(iterations):
        assert iterations == server._BENCHMARK_ITERATIONS
        calls["rsa"] += 1
        return {"keygen_ms": 4.0, "wrap_ms": 5.0, "unwrap_ms": 6.0}

    def fake_mlkem_benchmark(iterations):
        assert iterations == server._BENCHMARK_ITERATIONS
        calls["mlkem"] += 1
        return {"KeyGen": 1.0, "Encap": 2.0, "Decap": 3.0}

    monkeypatch.setattr(server, "_BENCHMARK_CACHE", None)
    monkeypatch.setattr(server, "_benchmark_now", lambda: clock["now"])
    monkeypatch.setattr(server, "_benchmark_rsa", fake_rsa_benchmark)
    monkeypatch.setattr(server, "benchmark_mlkem", fake_mlkem_benchmark)

    assert client.get("/api/benchmark", headers=_AUTH_HEADERS).status_code == 403
    admin_headers = {"Authorization": f"Bearer {_ADMIN_API_TOKEN}"}
    expected = {
        "rsa": {"keygen_ms": 4.0, "wrap_ms": 5.0, "unwrap_ms": 6.0},
        "mlkem": {
            "keygen_ms": 1.0,
            "encapsulate_ms": 2.0,
            "decapsulate_ms": 3.0,
        },
    }

    first = client.get("/api/benchmark", headers=admin_headers)
    second = client.get("/api/benchmark", headers=admin_headers)
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json() == expected
    assert calls == {"rsa": 1, "mlkem": 1}

    clock["now"] += server.BENCHMARK_CACHE_SECONDS
    third = client.get("/api/benchmark", headers=admin_headers)
    assert third.status_code == 200
    assert calls == {"rsa": 2, "mlkem": 2}


def test_rsa_benchmark_measures_keygen_wrap_and_unwrap():
    results = server._benchmark_rsa(iterations=1)

    assert set(results) == {"keygen_ms", "wrap_ms", "unwrap_ms"}
    assert all(value > 0 for value in results.values())


def test_benchmark_chart_fetches_measured_endpoint(client):
    page = client.get("/").text

    assert "fetch('/api/benchmark'" in page
    assert "metrics.rsa.keygen_ms" in page
    assert "metrics.mlkem.encapsulate_ms" in page
    assert "120.5" not in page


def test_local_tailwind_asset_matches_page_integrity(client):
    response = client.get("/")
    match = re.search(
        r'<script src="/static/vendor/tailwindcss-3\.4\.17\.js"\s+integrity="([^"]+)"',
        response.text,
    )
    assert match is not None

    asset_path = (
        Path(server.__file__).resolve().parent
        / "static"
        / "vendor"
        / "tailwindcss-3.4.17.js"
    )
    expected_integrity = "sha384-" + base64.b64encode(
        hashlib.sha384(asset_path.read_bytes()).digest()
    ).decode("ascii")
    assert match.group(1) == expected_integrity


def test_local_tailwind_asset_is_served(client):
    response = client.get("/static/vendor/tailwindcss-3.4.17.js")
    assert response.status_code == 200


@pytest.mark.parametrize(
    "path",
    ["/static/server.py", "/static/vendor/../../server.py"],
)
def test_static_vendor_mount_does_not_expose_other_files(client, path):
    response = client.get(path)
    assert response.status_code == 404


def test_authenticated_api_round_trip_and_unregistered_tamper_rejection(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        server,
        "select_security_mode",
        lambda analysis: {
            "security_mode": "RSA_HYBRID",
            "reason": "test decision",
            "is_fallback": False,
        },
    )
    plaintext = "synthetic payload for API integration"
    encrypted = client.post(
        "/api/encrypt",
        data={"text": plaintext},
        headers=_AUTH_HEADERS,
    )
    assert encrypted.status_code == 200
    package_b64 = encrypted.json()["package_b64"]

    decrypted = client.post(
        "/api/decrypt",
        data={"payload_b64": package_b64},
        headers=_AUTH_HEADERS,
    )
    assert decrypted.status_code == 200
    assert decrypted.json()["plaintext"] == plaintext

    different_owner = client.post(
        "/api/decrypt",
        data={"payload_b64": package_b64},
        headers={"Authorization": f"Bearer {_OTHER_API_TOKEN}"},
    )
    assert different_owner.status_code == 404
    assert "plaintext" not in different_owner.json()

    package = bytearray(base64.b64decode(package_b64))
    package[-1] ^= 1
    tampered_b64 = base64.b64encode(package).decode("ascii")
    tampered = client.post(
        "/api/decrypt",
        data={"payload_b64": tampered_b64},
        headers=_AUTH_HEADERS,
    )
    assert tampered.status_code == 404
    assert "plaintext" not in tampered.json()
