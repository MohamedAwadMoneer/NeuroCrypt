"""
Train + evaluate the IsolationForest used by ai_guard.py   (Member 7)

Run from the project root:
    python -m modules.intrusion_detection.train_model

What it does
  1. Generates SIMULATED sessions (no real traffic exists in a student project):
       normal  -> light, human-like usage, rare mistyped keys
       attack  -> brute-force / flooding / tampering patterns
  2. Trains IsolationForest on NORMAL sessions only (unsupervised).
  3. Evaluates on unseen data:  Detection Rate, False Positive Rate (model only)
  4. Measures the end-to-end response time of check_and_log_event()
  5. Saves: models/isolation_forest.joblib, dataset/ids_*.csv, docs/ids_metrics.json

Feature vector (same order as ai_guard._extract_features):
    [requests_per_min, failed_ratio, avg_interval_sec, tamper_count]
"""
from __future__ import annotations

import csv
import json
import statistics
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(__file__).resolve().parent / "models" / "isolation_forest.joblib"
FEATURES = ["requests_per_min", "failed_ratio", "avg_interval_sec", "tamper_count"]
SEED = 42


# ---------------------------------------------------------------- data ----
def make_normal(n: int, rng: np.random.Generator) -> np.ndarray:
    rpm = rng.uniform(3, 14, n).round()
    # ~85% perfect sessions, the rest have one mistyped attempt (<= ~1/3 failures)
    ratio = np.where(rng.random(n) < 0.85, 0.0, rng.uniform(0.05, 0.34, n))
    interval = (60.0 / rpm) * rng.uniform(0.8, 1.4, n)
    tamper = np.zeros(n)
    return np.column_stack([rpm, ratio, interval, tamper])


ATTACK_KINDS = {0: "brute_force", 1: "flooding", 2: "slow_tampering"}


def make_attack(n: int, rng: np.random.Generator, kind: int | None = None) -> np.ndarray:
    kinds = rng.integers(0, 3, n) if kind is None else np.full(n, kind)
    out = np.zeros((n, 4))
    for i, k in enumerate(kinds):
        if k == 0:    # brute-force with wrong keys
            out[i] = [rng.uniform(6, 60), rng.uniform(0.8, 1.0), rng.uniform(0.2, 6.0), rng.integers(0, 3)]
        elif k == 1:  # flooding (mostly "successful" requests, very fast)
            out[i] = [rng.uniform(25, 120), rng.uniform(0.0, 0.2), rng.uniform(0.1, 2.0), 0]
        else:         # slow tampering with modified ciphertext
            out[i] = [rng.uniform(3, 10), rng.uniform(0.6, 1.0), rng.uniform(5.0, 20.0), rng.integers(3, 8)]
    return out


def rules_flag(X: np.ndarray) -> np.ndarray:
    """Would the deterministic WARNING/BLOCK rules fire for these sessions?"""
    from .ai_guard import WARN_FAILED_PER_MIN, WARN_REQUESTS_PER_MIN

    failed = np.round(X[:, 0] * X[:, 1])  # window = 60 s -> requests == rpm
    return (X[:, 0] >= WARN_REQUESTS_PER_MIN) | (failed >= WARN_FAILED_PER_MIN)


def save_csv(path: Path, X: np.ndarray, label: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FEATURES + (["label"] if label else []))
        for row in X:
            w.writerow([round(float(v), 4) for v in row] + ([label] if label else []))


# ------------------------------------------------------------- training ----
def build_model(seed: int = SEED) -> IsolationForest:
    """Fit the IsolationForest on simulated NORMAL sessions (deterministic)."""
    rng = np.random.default_rng(seed)
    model = IsolationForest(n_estimators=200, contamination=0.02, random_state=seed)
    return model.fit(make_normal(2000, rng))


def main() -> dict:
    rng = np.random.default_rng(SEED)
    X_train = make_normal(2000, rng)
    X_norm_test = make_normal(1000, rng)
    X_att_test = make_attack(1000, rng)

    model = IsolationForest(n_estimators=200, contamination=0.02, random_state=SEED)
    model.fit(X_train)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    save_csv(ROOT / "dataset" / "ids_training_normal.csv", X_train, "normal")
    save_csv(ROOT / "dataset" / "ids_test_normal.csv", X_norm_test, "normal")
    save_csv(ROOT / "dataset" / "ids_test_attack.csv", X_att_test, "attack")

    flag = lambda X: model.predict(X) == -1  # noqa: E731
    fpr = float(flag(X_norm_test).mean())
    fpr_combined = float((flag(X_norm_test) | rules_flag(X_norm_test)).mean())
    per_kind = {}
    for k, name in ATTACK_KINDS.items():
        Xa = make_attack(500, rng, kind=k)
        per_kind[name] = {
            "model_only": round(float(flag(Xa).mean()), 3),
            "rules_only": round(float(rules_flag(Xa).mean()), 3),
            "combined": round(float((flag(Xa) | rules_flag(Xa)).mean()), 3),
        }
    detection = float(flag(X_att_test).mean())
    detection_combined = float((flag(X_att_test) | rules_flag(X_att_test)).mean())

    # ---- end-to-end latency of the whole guard (SQLite + rules + model) ----
    from . import ai_guard

    with tempfile.TemporaryDirectory() as tmp:
        ai_guard.set_db_path(str(Path(tmp) / "bench.db"))
        ai_guard.reload_model()
        times = []
        for i in range(200):
            t0 = time.perf_counter()
            ai_guard.check_and_log_event(f"bench-{i % 50}", "/api/decrypt", True)
            times.append((time.perf_counter() - t0) * 1000)
    metrics = {
        "model": "IsolationForest(n_estimators=200, contamination=0.02)",
        "train_samples_normal": len(X_train),
        "test_samples_normal": len(X_norm_test),
        "test_samples_attack": len(X_att_test),
        "model_detection_rate": round(detection, 4),
        "model_false_positive_rate": round(fpr, 4),
        "combined_detection_rate": round(detection_combined, 4),
        "combined_false_positive_rate": round(fpr_combined, 4),
        "per_attack_type": per_kind,
        "guard_latency_ms_mean": round(statistics.mean(times), 3),
        "guard_latency_ms_p95": round(sorted(times)[int(0.95 * len(times)) - 1], 3),
        "note": "Simulated data only. Rule-based blocking is deterministic; the model only raises WARNING.",
    }
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "ids_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


if __name__ == "__main__":
    main()
