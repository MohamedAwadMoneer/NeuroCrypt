"""
NeuroCrypt - Member 7: AI Guard & Intrusion Detection System (IDS)
==================================================================

Two defence layers:

1. Deterministic rules (100% predictable, they decide BLOCK):
     * Sliding-window rate limit : > MAX_REQUESTS_PER_MIN requests in 60 s
     * Brute-force protection    : >= MAX_FAILED_PER_MIN failed/tampered
                                   attempts in 60 s
   Either one blocks the client for BLOCK_DURATION_SEC.

2. AI layer (scikit-learn IsolationForest, can only raise a WARNING):
   Looks at the client's last 60 s as a feature vector
   [requests_per_min, failed_ratio, avg_interval_sec, tamper_count].
   If the model file is missing / unreadable the guard silently keeps
   working with the rules only.

Public contract (agreed with Member 8):

    check_and_log_event(client_id, endpoint, success, event_type="DECRYPT") -> dict
    get_recent_events(limit=50) -> list[dict]

Extra helpers: is_blocked(), get_blocked_clients(), reset_client(), set_db_path().

Recommended usage inside the backend (decrypt route):

    guard = is_blocked(client_id)            # 1) cheap pre-check, no logging
    if guard["blocked"]: raise HTTPException(429, ...)
    ok = try_decrypt(...)                    # 2) the real work
    res = check_and_log_event(client_id, "/api/decrypt", ok,
                              "DECRYPT" if ok else "TAMPER" / "DECRYPT")
    if not res["allowed"]: raise HTTPException(429, res["alert_message"])
"""
from __future__ import annotations

import os
import sqlite3
import threading
import warnings
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
WINDOW_SEC = 60                 # sliding window length
MAX_REQUESTS_PER_MIN = 20       # > 20 requests in window  -> BLOCKED
MAX_FAILED_PER_MIN = 5          # >= 5 failed attempts      -> BLOCKED
WARN_REQUESTS_PER_MIN = 15      # >= 15 requests            -> WARNING
WARN_FAILED_PER_MIN = 3         # >= 3 failed attempts      -> WARNING
BLOCK_DURATION_SEC = 120        # temporary ban (2 minutes)
MIN_EVENTS_FOR_ML = 3           # don't ask the model about 1-2 events (noise)

FAILED_EVENT_TYPES = {"TAMPER", "TAMPER_DETECTED"}  # always counted as a failure
IGNORED_EVENT_TYPES = {"BLOCKED_ATTEMPT"}  # not counted in the window

_TS_FMT = "%Y-%m-%d %H:%M:%S.%f"  # UTC, sortable as plain text

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MODEL_PATH = Path(__file__).resolve().parent / "models" / "isolation_forest.joblib"

_DB_PATH: str = os.environ.get("NEUROCRYPT_DB", str(_PROJECT_ROOT / "neurocrypt.db"))
_lock = threading.RLock()
_model = None
_model_loaded = False

# Same tables as server.py (column is client_ip). Extra columns (endpoint,
# message, reason) are added automatically to an existing neurocrypt.db.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS security_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  client_ip TEXT,
  event_type TEXT,
  success INTEGER,
  threat_level TEXT,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS blocked_clients (
  client_ip TEXT PRIMARY KEY,
  blocked_until DATETIME
);
"""
_EXTRA_COLUMNS = {
    "security_events": {"endpoint": "TEXT", "message": "TEXT"},
    "blocked_clients": {"reason": "TEXT"},
}


def _migrate(conn: sqlite3.Connection) -> None:
    for table, cols in _EXTRA_COLUMNS.items():
        existing = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        for name, typ in cols.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_sec_events_client_time ON security_events (client_ip, created_at)"
    )
    conn.commit()


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def set_db_path(path: str) -> None:
    """Point the guard to another SQLite file (used by tests / Member 8)."""
    global _DB_PATH
    with _lock:
        _DB_PATH = str(path)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)  # naive UTC


def _fmt(dt: datetime) -> str:
    return dt.strftime(_TS_FMT)


def _parse(s: str) -> datetime:
    for fmt in (_TS_FMT, "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognised timestamp: {s!r}")


@contextmanager
def _db():
    """Open a connection, make sure the tables exist, always close it."""
    conn = sqlite3.connect(_DB_PATH, timeout=10)
    try:
        conn.row_factory = sqlite3.Row
        conn.executescript(_SCHEMA)  # idempotent, same tables as server.py
        _migrate(conn)
        yield conn
    finally:
        conn.close()


def _load_model():
    """Load the IsolationForest once; if the pickle is unreadable (different
    numpy / scikit-learn version) retrain it in-process (< 1 s, synthetic data).
    Returns None only if scikit-learn itself is unavailable."""
    global _model, _model_loaded
    if _model_loaded:
        return _model
    _model_loaded = True
    try:
        import joblib

        if _MODEL_PATH.exists():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _model = joblib.load(_MODEL_PATH)
    except Exception:
        _model = None
    if _model is None:
        try:
            from .train_model import build_model

            _model = build_model()
            try:
                import joblib

                _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(_model, _MODEL_PATH)
            except Exception:
                pass  # read-only disk: keep the in-memory model
        except Exception:
            _model = None
    return _model


def model_available() -> bool:
    """True if the AI layer is active (False -> rules-only mode)."""
    return _load_model() is not None


def reload_model() -> None:
    """Force re-loading the model (after re-training)."""
    global _model, _model_loaded
    _model, _model_loaded = None, False
    _load_model()


def _extract_features(rows: list[sqlite3.Row]) -> list[float]:
    """[requests_per_min, failed_ratio, avg_interval_sec, tamper_count]"""
    n = len(rows)
    if n == 0:
        return [0.0, 0.0, float(WINDOW_SEC), 0.0]
    failed = sum(1 for r in rows if (not r["success"]) or r["event_type"] in FAILED_EVENT_TYPES)
    tamper = sum(1 for r in rows if r["event_type"] in FAILED_EVENT_TYPES)
    times = sorted(_parse(r["created_at"]) for r in rows)
    if n >= 2:
        gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
        avg_interval = sum(gaps) / len(gaps)
    else:
        avg_interval = float(WINDOW_SEC)
    return [float(n) * 60.0 / WINDOW_SEC, failed / n, avg_interval, float(tamper)]


def _ml_is_anomaly(features: list[float]) -> bool:
    model = _load_model()
    if model is None:
        return False
    try:
        return int(model.predict([features])[0]) == -1
    except Exception:
        return False


def _window_rows(conn: sqlite3.Connection, client_id: str, now: datetime) -> list[sqlite3.Row]:
    since = _fmt(now - timedelta(seconds=WINDOW_SEC))
    placeholders = ",".join("?" * len(IGNORED_EVENT_TYPES))
    return conn.execute(
        f"""SELECT event_type, success, created_at FROM security_events
            WHERE client_ip = ? AND created_at >= ?
              AND COALESCE(event_type,'') NOT IN ({placeholders})
            ORDER BY created_at""",
        (client_id, since, *IGNORED_EVENT_TYPES),
    ).fetchall()


def _active_block(conn: sqlite3.Connection, client_id: str, now: datetime) -> Optional[sqlite3.Row]:
    row = conn.execute(
        "SELECT client_ip, blocked_until, reason FROM blocked_clients WHERE client_ip = ?",
        (client_id,),
    ).fetchone()
    if row is None:
        return None
    if _parse(row["blocked_until"]) > now:
        return row
    conn.execute("DELETE FROM blocked_clients WHERE client_ip = ?", (client_id,))  # expired
    conn.commit()
    return None


def _insert_event(conn, client_id, endpoint, event_type, success, threat, message, now):
    conn.execute(
        """INSERT INTO security_events
           (client_ip, endpoint, event_type, success, threat_level, message, created_at)
           VALUES (?,?,?,?,?,?,?)""",
        (client_id, endpoint, event_type, int(bool(success)), threat, message, _fmt(now)),
    )


def _iso(s: str) -> str:
    return _parse(s).isoformat()


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def is_blocked(client_id: str, now: Optional[datetime] = None) -> dict:
    """Read-only pre-check (does NOT log anything). Use before the real work."""
    now = now or _utcnow()
    with _lock, _db() as conn:
        row = _active_block(conn, client_id, now)
    if row is None:
        return {"blocked": False, "blocked_until": None, "reason": None}
    return {"blocked": True, "blocked_until": _iso(row["blocked_until"]), "reason": row["reason"]}


def check_and_log_event(
    client_id: str,
    endpoint: str,
    success: bool,
    event_type: str = "DECRYPT",
    now: Optional[datetime] = None,
) -> dict:
    """
    Log one event in SQLite, then evaluate rate limit / brute-force / IsolationForest.

    event_type: "DECRYPT" | "ENCRYPT" | "ANALYZE" | "STEGO" | "TAMPER" ...
                ("TAMPER" = GCM InvalidTag / AAD mismatch -> always a failure)
    now: optional UTC datetime, only for tests / simulations.

    Returns:
        {
          "allowed": bool,          # False -> backend answers HTTP 429 / 403
          "status": "SAFE" | "WARNING" | "BLOCKED",
          "threat_level": "Low" | "Medium" | "Critical",
          "alert_message": str,
          "blocked_until": ISO string | None
        }
    """
    now = now or _utcnow()
    event_type = (event_type or "DECRYPT").upper()

    with _lock, _db() as conn:
        # 1) Already banned? -> reject immediately, don't extend the ban.
        active = _active_block(conn, client_id, now)
        if active is not None:
            msg = f"Client is temporarily blocked: {active['reason']}"
            _insert_event(conn, client_id, endpoint, "BLOCKED_ATTEMPT", False, "Critical", msg, now)
            conn.commit()
            return {
                "allowed": False,
                "status": "BLOCKED",
                "threat_level": "Critical",
                "alert_message": msg,
                "blocked_until": _iso(active["blocked_until"]),
            }

        # 2) Log the event, then look at the last 60 s (including this event).
        _insert_event(conn, client_id, endpoint, event_type, success, "Low", "Normal activity", now)
        rows = _window_rows(conn, client_id, now)
        n = len(rows)
        failed = sum(1 for r in rows if (not r["success"]) or r["event_type"] in FAILED_EVENT_TYPES)

        status, threat, msg, blocked_until = "SAFE", "Low", "Normal activity", None
        block_reason = None

        # 3) Deterministic rules -> BLOCK
        if failed >= MAX_FAILED_PER_MIN:
            block_reason = f"Brute-force suspected: {failed} failed attempts in {WINDOW_SEC}s"
        elif n > MAX_REQUESTS_PER_MIN:
            block_reason = f"Rate limit exceeded: {n} requests in {WINDOW_SEC}s (max {MAX_REQUESTS_PER_MIN})"

        if block_reason:
            until = now + timedelta(seconds=BLOCK_DURATION_SEC)
            conn.execute(
                "INSERT OR REPLACE INTO blocked_clients (client_ip, blocked_until, reason) VALUES (?,?,?)",
                (client_id, _fmt(until), block_reason),
            )
            status, threat, msg, blocked_until = "BLOCKED", "Critical", block_reason, until.isoformat()
        else:
            # 4) Rule-based WARNING levels
            if failed >= WARN_FAILED_PER_MIN:
                status, threat = "WARNING", "Medium"
                msg = f"Suspicious activity: {failed} failed attempts in {WINDOW_SEC}s"
            elif n >= WARN_REQUESTS_PER_MIN:
                status, threat = "WARNING", "Medium"
                msg = f"High request rate: {n} requests in {WINDOW_SEC}s"
            # 5) AI layer (only raises, never blocks by itself)
            if status == "SAFE" and n >= MIN_EVENTS_FOR_ML:
                if _ml_is_anomaly(_extract_features(rows)):
                    status, threat = "WARNING", "Medium"
                    msg = "AI Guard: anomalous session behaviour (Isolation Forest)"

        # 6) Store the final verdict on the event we just logged.
        conn.execute(
            """UPDATE security_events SET threat_level = ?, message = ?
               WHERE id = (SELECT MAX(id) FROM security_events WHERE client_ip = ?)""",
            (threat, msg, client_id),
        )
        conn.commit()

    return {
        "allowed": status != "BLOCKED",
        "status": status,
        "threat_level": threat,
        "alert_message": msg,
        "blocked_until": blocked_until,
    }


def get_recent_events(limit: int = 50) -> list[dict]:
    """Newest first. Keys = security_events columns (ready for the UI table)."""
    limit = max(1, min(int(limit), 1000))
    with _lock, _db() as conn:
        rows = conn.execute(
            """SELECT id, client_ip, endpoint, event_type, success, threat_level, message, created_at
               FROM security_events ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(r) | {"success": bool(r["success"]), "client_id": r["client_ip"]} for r in rows]


def get_blocked_clients(now: Optional[datetime] = None) -> list[dict]:
    """Currently active bans (expired ones are ignored)."""
    now = now or _utcnow()
    with _lock, _db() as conn:
        rows = conn.execute("SELECT client_ip, blocked_until, reason FROM blocked_clients").fetchall()
    return [
        {"client_id": r["client_ip"], "client_ip": r["client_ip"], "blocked_until": _iso(r["blocked_until"]), "reason": r["reason"]}
        for r in rows
        if _parse(r["blocked_until"]) > now
    ]


def reset_client(client_id: str, keep_events: bool = False) -> None:
    """Lift the ban of one client. By default also wipes its event history
    (used by tests / demos); keep_events=True keeps the audit log."""
    with _lock, _db() as conn:
        conn.execute("DELETE FROM blocked_clients WHERE client_ip = ?", (client_id,))
        if not keep_events:
            conn.execute("DELETE FROM security_events WHERE client_ip = ?", (client_id,))
        conn.commit()
