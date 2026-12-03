# NeuroCrypt

NeuroCrypt is a web application that classifies the sensitivity of submitted text, selects an encryption mode from that classification, encrypts the text, and can optionally hide the encrypted package inside a PNG or BMP image. A separate intrusion-detection layer logs requests and blocks clients that behave like brute-force or flooding sources.

It was built as a course project for Computer Security and Cryptography. It is a prototype for study and demonstration, not a production system (see [Limitations](#limitations)).

## Overview

A request to `POST /api/encrypt` goes through these stages:

1. Sensitivity analysis: a regex detector and a trained text classifier each assign LOW, MEDIUM or HIGH. The higher of the two wins.
2. Mode selection: LOW maps to `AES_ONLY`, MEDIUM to `RSA_HYBRID`, HIGH to `PQC_HYBRID`.
3. Encryption: the text is encrypted with AES-256-GCM. Depending on the mode, the key is a random key kept server-side, or is derived with HKDF-SHA256 from secrets wrapped with RSA-2048-OAEP and, in the post-quantum mode, also from an ML-KEM-768 shared secret.
4. Packaging: the result is serialized into a binary format with magic bytes `NCR2`.
5. Optional steganography: if a cover image is uploaded, the package is embedded in its least significant bits and a PNG is returned.
6. Bookkeeping: the package fingerprint (SHA-256), mode and owner are stored in SQLite. Request outcomes are reported to the intrusion-detection module.

`POST /api/decrypt` reverses this. It looks up the fingerprint for the authenticated owner, passes the stored mode to the decryptor as the expected mode, and returns plaintext only if the AES-GCM tag verifies.

## Architecture

```
text (+ optional cover image)
        |
        v
  sensitivity_analyzer  ->  decision_engine  ->  hybrid_crypto
  (regex + ML, max)         (LOW/MED/HIGH         |-- symmetric_crypto (AES-256-GCM)
                             -> mode)             |-- rsa_crypto (RSA-2048-OAEP)
                                                  |-- post_quantum (ML-KEM-768)
                                                  `-- wire (NCR2 binary format)
                                                        |
                                                        v
                                              steganography (optional LSB embed)
                                                        |
                                                        v
                                         SQLite: encrypted_packages
  intrusion_detection (ai_guard) wraps both routes: block check before, event log after.
```

Key schedule in `hybrid_crypto/hybrid_engine.py`: the AES key is `HKDF-SHA256(IKM = S_RSA || S_KEM, salt, info = "NeuroCrypt-v1|<MODE>")`. The same info string is used as AES-GCM associated data, so a package cannot be re-labelled with a different mode without failing authentication. The salt is 16 random bytes, the nonce 12 bytes, the tag 16 bytes.

## Modules

| Path | Purpose |
|---|---|
| `server.py` | FastAPI app. Routes, bearer-token auth, request size limits, SQLite storage, wrapping of stored AES keys, and the single-page dashboard served at `/`. |
| `modules/sensitivity_analyzer/` | `regex_detector.py` finds credit cards, API keys, passwords, secret tokens, private keys, national IDs, IBANs (HIGH) and emails, phone numbers (MEDIUM) after Unicode normalization. `analyzer.py` combines this with a calibrated TF-IDF and logistic regression model. `train_model.py` and `evaluate_model.py` train and evaluate it. |
| `modules/decision_engine/` | `decision.py` maps the analysis to a security mode using `policy_config.json`. |
| `modules/symmetric_crypto/` | `aes_gcm.py`: AES-256-GCM with 12-byte nonces and optional associated data. |
| `modules/rsa_crypto/` | `rsa_oaep.py`: RSA-2048 key generation and OAEP (SHA-256) wrapping of a 32-byte secret. |
| `modules/post_quantum/` | `mlkem_768.py`: ML-KEM-768 key generation, encapsulation, decapsulation and a timing benchmark. |
| `modules/hybrid_crypto/` | `hybrid_engine.py` (encrypt/decrypt for the three modes), `wire.py` (NCR2 format), `keystore.py` (persistent server key files). |
| `modules/steganography/` | `lsb_stego.py`: LSB embedding and extraction for PNG and BMP, capacity check, MSE and PSNR. |
| `modules/intrusion_detection/` | `ai_guard.py` (rules, SQLite event log, IsolationForest warning layer), `attack_simulator.py` (brute-force demo), `train_model.py` (trains the model on simulated sessions). |
| `dataset/` | CSV files for training and testing the sensitivity model and the intrusion-detection model, and `generate_dummy_data.py`. |
| `tests/`, `modules/*/tests/` | pytest suites. |
| `demo_integration.py` | Prints the analyzer and decision engine output for one sample string. |
| `static/vendor/` | Vendored `tailwindcss-3.4.17.js`, the only static directory the server exposes. |

## Installation

Python 3 is required. The project was developed on Windows with PowerShell; the commands below use a POSIX shell and work the same way with the obvious syntax changes.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins `joblib`, `numpy`, `pandas` and `scikit-learn`; `cryptography`, `hypothesis`, `pytest`, `fastapi`, `uvicorn`, `httpx`, `pillow` and `python-multipart` are unpinned.

The saved `.joblib` models were produced with the pinned scikit-learn and NumPy versions. The sensitivity model is checked against its `.sha256` and `model_meta.json` files before loading, and a mismatch makes the analyzer fall back to HIGH.

ML-KEM uses `cryptography` when it provides `MLKEM768PrivateKey`. Otherwise `mlkem_768.py` falls back to the `kyber-py` package, which is not listed in `requirements.txt`. If your installed `cryptography` has no ML-KEM support, install `kyber-py` as well.

## Running the server

The server refuses to start encrypting without two environment variables:

- `NEUROCRYPT_MASTER_KEY`: at least 32 UTF-8 bytes with at least 16 distinct byte values. Used to wrap stored AES keys.
- `NEUROCRYPT_API_TOKENS`: a JSON object mapping owner IDs to tokens of at least 32 bytes, with unique tokens. The owner ID `admin` is the administrator.

```
export NEUROCRYPT_MASTER_KEY="<at least 32 characters>"
export NEUROCRYPT_API_TOKENS='{"alice":"<at least 32 characters>","admin":"<at least 32 characters>"}'
python server.py
```

The dashboard is then at `http://127.0.0.1:8000/`. Optional variables:

| Variable | Default |
|---|---|
| `NEUROCRYPT_HOST` | `127.0.0.1` |
| `NEUROCRYPT_PORT` | `8000` |
| `NEUROCRYPT_DB_FILE` | `neurocrypt.db` |
| `NEUROCRYPT_KEYS_DIR` | `keys` |
| `NEUROCRYPT_CORS_ORIGINS` | `http://127.0.0.1:8000,http://localhost:8000` |

On first start the server creates the key directory (RSA and ML-KEM key pairs), the SQLite database and a `<db file>.kek_salt` file. `.gitignore` excludes `keys/`, `*.pem`, `*.key`, `*.bin` and `*.db`.

The dashboard page loads Chart.js from the jsDelivr CDN (with a subresource integrity hash), so the benchmark chart needs internet access. Tailwind is served locally.

### API

All routes require the header `Authorization: Bearer <token>`.

| Route | Access | Description |
|---|---|---|
| `POST /api/encrypt` | any owner | Form fields `text` and optional `cover_image`. Returns analysis, decision, Base64 package and optional stego image. |
| `POST /api/decrypt` | any owner | Form field `payload_b64` or file `stego_image` (exactly one). Returns plaintext. |
| `GET /api/security/events` | admin | The 15 most recent intrusion-detection events. |
| `POST /api/security/simulate-attack` | admin | Logs six simulated tamper events for the caller's IP, which triggers a block. |
| `GET /api/benchmark` | admin | Measured RSA and ML-KEM timings, cached for 300 seconds. |

Limits: request body 12 MiB, image 10 MiB, 8,000,000 pixels, package 2 MiB, text 100,000 characters.

### Other commands

```
python demo_integration.py
python -m modules.intrusion_detection.attack_simulator --attempts 10 --delay 0.5
python -m modules.intrusion_detection.train_model
python -m modules.sensitivity_analyzer.train_model
python -m modules.sensitivity_analyzer.evaluate_model
```

Retraining the sensitivity model rewrites the model file together with its `.sha256` and `model_meta.json`. `model_meta.json` records that the shipped model was trained on `dataset/sensitivity_dataset_v2_augmented.csv` (1,660 rows, calibration method sigmoid, random state 42). The default `DATASET_PATH` in `train_model.py` points to `dataset/sensitivity_dataset.csv`, so pass the dataset you intend to use or check that constant before retraining.

## Running the tests

```
python -m pytest -q
```

`pytest.ini` sets `pythonpath = .` and `testpaths = modules tests`. The suites cover the regex detector, analyzer fail-closed behavior, property-based tests (Hypothesis), the decision engine, ML-KEM, steganography, the intrusion-detection module, server authentication and size limits, a benign-chat regression set, and integration of the pipeline. Adversarial inputs for the detector are in `tests/data/adversarial.csv`.

`hybrid_engine.py`, `rsa_oaep.py` and `lsb_stego.py` also contain their own `test_` functions and a built-in runner. Pytest does not collect them from `modules` because the files are not named `test_*.py`. Run them directly:

```
python -m modules.hybrid_crypto.hybrid_engine
python -m modules.rsa_crypto.rsa_oaep
python -m modules.steganography.lsb_stego
```

Run these from the project root.

## Intrusion detection

`ai_guard.py` keeps a 60-second sliding window per client (the server uses the client IP).

| State | Condition in the last 60 seconds | Effect |
|---|---|---|
| Warning | 15 or more requests, or 3 or more failed attempts | Request allowed, warning returned. |
| Blocked | more than 20 requests, or 5 or more failed attempts | Client blocked for 120 seconds. |
| Model warning | IsolationForest marks the window anomalous (needs at least 3 events) | Warning only. |

Blocking is decided by the rules alone. The IsolationForest model uses four features: requests per minute, failed ratio, average interval, and tamper count. It is trained on simulated normal sessions generated in `train_model.py`, not on real traffic. If the model file cannot be loaded, the rules keep working.

## Security design notes

- Fail closed. Analyzer errors, an unavailable or unverified model, over-long input and unknown modes resolve to HIGH and `PQC_HYBRID`. The analyzer takes the maximum of the regex and model severities, so the model cannot lower a regex result. A model prediction of LOW with confidence below 0.60 is raised to MEDIUM.
- Model integrity. The analyzer checks the model file against a stored SHA-256 and its metadata before calling `joblib.load`. This guards against accidental changes; it does not authenticate the model against an attacker who can edit both files.
- Library primitives only. AES-GCM, RSA-OAEP, HKDF and ML-KEM come from `cryptography` (or `kyber-py` for ML-KEM). The code contains no custom primitives.
- Mode binding. The mode is part of the HKDF info and the GCM associated data, and the server passes the stored mode as `expected_mode` on decrypt, so a package cannot be downgraded to a weaker mode.
- Hybrid derivation. In `PQC_HYBRID`, the AES key depends on both the RSA secret and the ML-KEM secret.
- Implicit rejection. A tampered ML-KEM ciphertext produces a different secret, so the later GCM tag check fails.
- Generic errors. Decryption failures return a generic message and no plaintext.
- Stored AES keys. For `AES_ONLY`, the random key is wrapped with AES-GCM under a key derived from `NEUROCRYPT_MASTER_KEY` with scrypt (N=2^14, r=8, p=1) and a persisted salt. The associated data binds the wrapped key to the package fingerprint and owner. Rows from an older single-SHA-256 wrapping are re-wrapped on first read.
- Owner separation. Decryption looks up the fingerprint together with the authenticated owner ID.
- Input limits. Body size, image size, pixel count, package size and text length are bounded. Only PNG and BMP are accepted as images.
- Steganography integrity. The embedded payload carries a 4-byte length and a SHA-256 digest; extraction fails the integrity check if the image was altered. LSB data does not survive lossy re-encoding, so JPEG and WebP are rejected.
- Authentication. Bearer tokens are compared with `hmac.compare_digest`. CORS is limited to the configured origins and credentials are not allowed.

## Limitations

- Prototype scope. Key storage in `keystore.py` is documented in the code as development-grade: private keys are plain files with 0600 permissions.
- RSA and ML-KEM keys are server-wide. All owners share one key pair; owner separation is enforced by the database lookup, not by per-owner keys.
- Client identification for the intrusion detector is the request IP. Clients behind a shared proxy or NAT share one record, and the server does not read forwarded headers.
- Tokens are static values set in an environment variable. There is no user registration, rotation or revocation.
- Steganography is plain sequential LSB embedding. It hides the package from casual inspection, but it is not designed to resist steganalysis.
- The sensitivity classifier is trained on small, mostly synthetic text datasets, and the intrusion-detection model on simulated sessions. Reported accuracy on these sets says little about real data.
- Regex rules are pattern-based and can miss unusual formats.
- There is no load testing or penetration testing.
- The dashboard is a single HTML string inside `server.py` and depends on a CDN for Chart.js.
- Several source files contain Arabic comments and docstrings, and `modules/intrusion_detection/README_MEMBER7.md` is written in Arabic.
- No security audit has been performed. Do not use this code to protect real secrets.

## Course project note

NeuroCrypt was developed as a team project for a Computer Security and Cryptography course. It illustrates how sensitivity classification, hybrid and post-quantum cryptography, steganography and basic intrusion detection can be combined in one service. It has not been reviewed for production use.
