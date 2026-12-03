"""
Brute-Force attack simulator for the live demo   (Member 7)

CLI (from the project root):
    python -m modules.intrusion_detection.attack_simulator
    python -m modules.intrusion_detection.attack_simulator --attempts 10 --delay 0.5

Backend hook (Member 8) for  POST /api/security/simulate-attack :
    from modules.intrusion_detection.attack_simulator import run_attack_simulation
    return run_attack_simulation()

The simulator sends N consecutive FAILED decrypt attempts (wrong keys) for a
fixed fake client id. The 5th failure triggers the temporary ban and every
following attempt is rejected instantly - exactly what the live demo shows.
"""
from __future__ import annotations

import argparse
import time

from . import ai_guard

SIM_CLIENT_ID = "attacker-simulation"


def run_attack_simulation(
    attempts: int = 10,
    client_id: str = SIM_CLIENT_ID,
    endpoint: str = "/api/decrypt",
    delay_sec: float = 0.0,
    event_type: str = "BRUTE_FORCE_ATTACK",
    keep_history: bool = False,
) -> dict:
    """Run a brute-force simulation and return a JSON-friendly report."""
    ai_guard.reset_client(client_id, keep_events=keep_history)  # repeatable demo
    results, blocked_at = [], None
    for i in range(1, attempts + 1):
        res = ai_guard.check_and_log_event(client_id, endpoint, success=False, event_type=event_type)
        if blocked_at is None and res["status"] == "BLOCKED":
            blocked_at = i
        results.append({"attempt": i, **res})
        if delay_sec:
            time.sleep(delay_sec)
    return {
        "client_id": client_id,
        "attempts": attempts,
        "blocked_at_attempt": blocked_at,
        "attack_detected": blocked_at is not None,
        "final_status": results[-1]["status"],
        "blocked_until": results[-1]["blocked_until"],
        "results": results,
    }


def _main() -> None:
    ap = argparse.ArgumentParser(description="NeuroCrypt brute-force attack simulator")
    ap.add_argument("--attempts", type=int, default=10)
    ap.add_argument("--delay", type=float, default=0.3, help="seconds between attempts")
    args = ap.parse_args()

    print(f"[*] Simulating brute-force: {args.attempts} wrong-key decrypt attempts\n")
    report = run_attack_simulation(attempts=args.attempts, delay_sec=args.delay)
    for r in report["results"]:
        icon = {"SAFE": "[ OK ]", "WARNING": "[WARN]", "BLOCKED": "[BLOCK]"}[r["status"]]
        print(f"  attempt {r['attempt']:>2}  {icon}  allowed={str(r['allowed']):<5}  {r['alert_message']}")
    print()
    if report["attack_detected"]:
        print(f"[+] Attack detected and BLOCKED at attempt #{report['blocked_at_attempt']} "
              f"(ban until {report['blocked_until']} UTC)")
    else:
        print("[-] Attack was NOT blocked - check the thresholds in ai_guard.py")


if __name__ == "__main__":
    _main()
