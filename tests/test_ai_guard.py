"""Member 7 tests - run from project root:  pytest tests/test_ai_guard.py -v
(plain unittest.TestCase, so `python -m unittest tests.test_ai_guard` also works)"""
import sqlite3
import tempfile
from contextlib import closing
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from modules.intrusion_detection import ai_guard
from modules.intrusion_detection.attack_simulator import run_attack_simulation

T0 = datetime(2026, 1, 1, 12, 0, 0)


def at(sec: float) -> datetime:
    return T0 + timedelta(seconds=sec)


class GuardTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        ai_guard.set_db_path(str(Path(self._tmp.name) / "test.db"))

    def tearDown(self):
        self._tmp.cleanup()


class TestNormalTraffic(GuardTestCase):
    def test_normal_requests_are_safe(self):
        for i in range(5):
            r = ai_guard.check_and_log_event("alice", "/api/decrypt", True, now=at(i * 10))
            self.assertTrue(r["allowed"])
            self.assertEqual(r["status"], "SAFE")
            self.assertEqual(r["threat_level"], "Low")
            self.assertIsNone(r["blocked_until"])

    def test_single_mistake_is_not_flagged(self):
        r = ai_guard.check_and_log_event("alice", "/api/decrypt", False, now=at(0))
        self.assertTrue(r["allowed"])
        self.assertEqual(r["status"], "SAFE")

    def test_contract_keys(self):
        r = ai_guard.check_and_log_event("alice", "/api/encrypt", True, "ENCRYPT", now=at(0))
        self.assertEqual(set(r), {"allowed", "status", "threat_level", "alert_message", "blocked_until"})


class TestBruteForce(GuardTestCase):
    def test_five_failed_decrypts_block_the_client(self):
        results = [
            ai_guard.check_and_log_event("mallory", "/api/decrypt", False, now=at(i * 2)) for i in range(5)
        ]
        self.assertTrue(all(r["allowed"] for r in results[:4]))
        self.assertEqual(results[2]["status"], "WARNING")  # 3rd failure
        self.assertEqual(results[4]["status"], "BLOCKED")  # 5th failure
        self.assertFalse(results[4]["allowed"])
        self.assertEqual(results[4]["threat_level"], "Critical")
        self.assertIsNotNone(results[4]["blocked_until"])

    def test_requests_rejected_while_blocked_even_if_correct(self):
        for i in range(5):
            ai_guard.check_and_log_event("mallory", "/api/decrypt", False, now=at(i))
        r = ai_guard.check_and_log_event("mallory", "/api/decrypt", True, now=at(30))
        self.assertFalse(r["allowed"])
        self.assertEqual(r["status"], "BLOCKED")
        self.assertTrue(ai_guard.is_blocked("mallory", now=at(30))["blocked"])

    def test_block_expires_after_duration(self):
        for i in range(5):
            ai_guard.check_and_log_event("mallory", "/api/decrypt", False, now=at(i))
        just_before = at(4 + ai_guard.BLOCK_DURATION_SEC - 1)
        after = at(4 + ai_guard.BLOCK_DURATION_SEC + 1)
        self.assertFalse(ai_guard.check_and_log_event("mallory", "/api/decrypt", True, now=just_before)["allowed"])
        r = ai_guard.check_and_log_event("mallory", "/api/decrypt", True, now=after)
        self.assertTrue(r["allowed"])
        self.assertEqual(r["status"], "SAFE")
        self.assertFalse(ai_guard.is_blocked("mallory", now=after)["blocked"])

    def test_failures_spread_over_time_do_not_block(self):
        # 1 failure every 30 s -> never 5 inside a 60 s window
        for i in range(10):
            r = ai_guard.check_and_log_event("bob", "/api/decrypt", False, now=at(i * 30))
            self.assertTrue(r["allowed"], f"attempt {i}")

    def test_tamper_events_count_as_failures(self):
        last = None
        for i in range(5):
            last = ai_guard.check_and_log_event("eve", "/api/decrypt", True, "TAMPER", now=at(i))
        self.assertEqual(last["status"], "BLOCKED")

    def test_clients_are_independent(self):
        for i in range(5):
            ai_guard.check_and_log_event("mallory", "/api/decrypt", False, now=at(i))
        r = ai_guard.check_and_log_event("alice", "/api/decrypt", True, now=at(6))
        self.assertTrue(r["allowed"])


class TestRateLimit(GuardTestCase):
    def test_more_than_20_requests_per_minute_blocks(self):
        results = [
            ai_guard.check_and_log_event("bot", "/api/analyze", True, "ANALYZE", now=at(i * 2.5))
            for i in range(21)
        ]
        self.assertTrue(all(r["allowed"] for r in results[:20]))
        self.assertEqual(results[14]["status"], "WARNING")  # 15th request
        self.assertEqual(results[20]["status"], "BLOCKED")
        self.assertIn("Rate limit", results[20]["alert_message"])

    def test_exactly_20_requests_is_allowed(self):
        for i in range(20):
            r = ai_guard.check_and_log_event("bot", "/api/analyze", True, "ANALYZE", now=at(i * 2.9))
        self.assertTrue(r["allowed"])


class TestEventsAndHelpers(GuardTestCase):
    def test_get_recent_events_newest_first_with_limit(self):
        for i in range(7):
            ai_guard.check_and_log_event("alice", "/api/decrypt", True, now=at(i))
        ev = ai_guard.get_recent_events(limit=3)
        self.assertEqual(len(ev), 3)
        self.assertGreater(ev[0]["id"], ev[1]["id"])
        for key in ("client_id", "endpoint", "event_type", "success", "threat_level", "message", "created_at"):
            self.assertIn(key, ev[0])
        self.assertIsInstance(ev[0]["success"], bool)

    def test_blocked_attempts_are_logged(self):
        for i in range(6):
            ai_guard.check_and_log_event("mallory", "/api/decrypt", False, now=at(i))
        types = [e["event_type"] for e in ai_guard.get_recent_events(10)]
        self.assertIn("BLOCKED_ATTEMPT", types)

    def test_get_blocked_clients_and_reset(self):
        for i in range(5):
            ai_guard.check_and_log_event("mallory", "/api/decrypt", False, now=at(i))
        blocked = ai_guard.get_blocked_clients(now=at(10))
        self.assertEqual([b["client_id"] for b in blocked], ["mallory"])
        ai_guard.reset_client("mallory")
        self.assertEqual(ai_guard.get_blocked_clients(now=at(10)), [])
        self.assertTrue(ai_guard.check_and_log_event("mallory", "/api/decrypt", True, now=at(11))["allowed"])

    def test_sql_injection_in_client_id_is_harmless(self):
        evil = "x'; DROP TABLE security_events; --"
        ai_guard.check_and_log_event(evil, "/api/decrypt", True, now=at(0))
        self.assertEqual(ai_guard.get_recent_events(1)[0]["client_id"], evil)


class TestAIGuard(GuardTestCase):
    def setUp(self):
        super().setUp()
        if ai_guard._load_model() is None:
            self.skipTest("IsolationForest model not available")

    def test_model_catches_what_rules_miss(self):
        # 3 events, 2 failed -> below WARN_FAILED_PER_MIN (3), so ONLY the AI layer can react.
        ai_guard.check_and_log_event("ml", "/api/decrypt", True, now=at(0))
        ai_guard.check_and_log_event("ml", "/api/decrypt", False, now=at(10))
        r = ai_guard.check_and_log_event("ml", "/api/decrypt", False, now=at(20))
        self.assertEqual(r["status"], "WARNING")
        self.assertIn("AI Guard", r["alert_message"])
        self.assertTrue(r["allowed"])

    def test_model_stays_quiet_on_normal_session(self):
        for i in range(8):
            r = ai_guard.check_and_log_event("calm", "/api/decrypt", True, now=at(i * 7))
        self.assertEqual(r["status"], "SAFE")

    def test_model_alone_never_blocks(self):
        ai_guard.check_and_log_event("ml3", "/api/decrypt", True, now=at(0))
        ai_guard.check_and_log_event("ml3", "/api/decrypt", True, "TAMPER", now=at(10))
        r = ai_guard.check_and_log_event("ml3", "/api/decrypt", True, "TAMPER", now=at(20))
        self.assertTrue(r["allowed"])


class TestLegacySchema(GuardTestCase):
    """server.py already creates its own tables (client_ip, no endpoint/message)."""

    def test_works_on_existing_server_db_and_keeps_old_rows(self):
        db = str(Path(self._tmp.name) / "legacy.db")
        with closing(sqlite3.connect(db)) as c:  # closing(): Windows can't delete an open file
            c.execute("CREATE TABLE security_events (id INTEGER PRIMARY KEY AUTOINCREMENT, client_ip TEXT, "
                      "event_type TEXT, success INTEGER, threat_level TEXT, created_at DATETIME DEFAULT CURRENT_TIMESTAMP)")
            c.execute("CREATE TABLE blocked_clients (client_ip TEXT PRIMARY KEY, blocked_until DATETIME)")
            c.execute("INSERT INTO security_events (client_ip,event_type,success,threat_level) VALUES ('9.9.9.9','ENCRYPT',1,'Low')")
            c.commit()
        ai_guard.set_db_path(db)
        r = ai_guard.check_and_log_event("127.0.0.1", "/api/decrypt", True, "DECRYPT", now=at(0))
        self.assertTrue(r["allowed"])
        ev = ai_guard.get_recent_events(10)
        self.assertEqual({e["client_ip"] for e in ev}, {"127.0.0.1", "9.9.9.9"})
        self.assertIn("message", ev[0])

    def test_server_event_names_are_understood(self):
        last = None
        for i in range(5):
            last = ai_guard.check_and_log_event("10.0.0.1", "/api/decrypt", False, "DECRYPT_FAILED", now=at(i))
        self.assertEqual(last["status"], "BLOCKED")
        ai_guard.reset_client("10.0.0.1")
        for i in range(5):
            last = ai_guard.check_and_log_event("10.0.0.2", "/api/decrypt", True, "TAMPER_DETECTED", now=at(i))
        self.assertEqual(last["status"], "BLOCKED")


class TestModelFallback(GuardTestCase):
    def test_retrains_when_pickle_is_unreadable(self):
        bad = Path(self._tmp.name) / "bad.joblib"
        bad.write_bytes(b"not a pickle")
        old_path, old_model, old_flag = ai_guard._MODEL_PATH, ai_guard._model, ai_guard._model_loaded
        try:
            ai_guard._MODEL_PATH, ai_guard._model, ai_guard._model_loaded = bad, None, False
            self.assertTrue(ai_guard.model_available())
        finally:
            ai_guard._MODEL_PATH, ai_guard._model, ai_guard._model_loaded = old_path, old_model, old_flag


class TestAttackSimulator(GuardTestCase):
    def test_simulation_blocks_at_attempt_5(self):
        report = run_attack_simulation(attempts=10)
        self.assertTrue(report["attack_detected"])
        self.assertEqual(report["blocked_at_attempt"], 5)
        self.assertEqual(report["final_status"], "BLOCKED")
        self.assertTrue(all(not r["allowed"] for r in report["results"][4:]))

    def test_simulation_is_repeatable(self):
        a = run_attack_simulation(attempts=10)
        b = run_attack_simulation(attempts=10)
        self.assertEqual(a["blocked_at_attempt"], b["blocked_at_attempt"])


if __name__ == "__main__":
    unittest.main()
