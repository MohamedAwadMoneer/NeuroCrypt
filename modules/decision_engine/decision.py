import json
import logging
import math
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import TypedDict


class SecurityDecision(TypedDict):
    security_mode: str
    reason: str
    is_fallback: bool


_LOGGER = logging.getLogger(__name__)
_POLICY_PATH = (Path(__file__).resolve().parent / "policy_config.json").resolve()

# Immutable: runtime mutation (monkey-patching, a stray import) cannot downgrade a tier.
_POLICY: Mapping[str, str] = MappingProxyType(
    {"LOW": "AES_ONLY", "MEDIUM": "RSA_HYBRID", "HIGH": "PQC_HYBRID"}
)
_KNOWN_LEVELS: frozenset[str] = frozenset(_POLICY)
_RANK: dict[str, int] = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
_FAIL_CLOSED_MODE = "PQC_HYBRID"
DECISION_CONFIDENCE_FLOOR = 0.60

# The JSON file is a tamper tripwire only: the live mapping is _POLICY.
try:
    with _POLICY_PATH.open(encoding="utf-8") as policy_file:
        _loaded_policy = json.load(policy_file)
    if _loaded_policy != dict(_POLICY):
        raise ValueError("Policy does not match the strict security-mode mapping.")
    CONFIG_FALLBACK = False
except Exception as exc:  # noqa: BLE001
    CONFIG_FALLBACK = True
    _LOGGER.warning(
        "Could not load policy configuration from %s (%s); using defaults.",
        _POLICY_PATH,
        type(exc).__name__,
    )

policy_config: Mapping[str, str] = _POLICY


def _validated_confidence(raw: object) -> float:
    """Accept only a real, finite number in [0, 1]. bool and strings are rejected."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError("confidence_score must be a real number.")
    value = float(raw)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("confidence_score must be finite and within [0, 1].")
    return value


def _select(analysis_result: object) -> SecurityDecision:
    if not isinstance(analysis_result, Mapping):
        raise TypeError("analysis_result must be a mapping.")

    # Strict contract: all three keys are mandatory. A missing key is an error,
    # never a default (the old 1.0 default for confidence was fail-open).
    level = analysis_result["sensitivity_level"]
    raw_confidence = analysis_result["confidence_score"]
    analyzer_fallback = analysis_result["is_fallback"]

    if not isinstance(level, str) or level not in _KNOWN_LEVELS:
        raise ValueError("analysis_result has an unknown sensitivity level.")
    confidence = _validated_confidence(raw_confidence)
    if not isinstance(analyzer_fallback, bool):
        raise TypeError("is_fallback must be a bool.")

    effective = level
    if analyzer_fallback:
        effective = "HIGH"
        reason = (
            f"Analyzer reported fallback (level {level}); "
            f"escalated to HIGH and mapped to {_POLICY['HIGH']}"
        )
    elif level == "LOW" and confidence < DECISION_CONFIDENCE_FLOOR:
        effective = "MEDIUM"
        reason = (
            f"LOW confidence below {DECISION_CONFIDENCE_FLOOR:.2f}; "
            f"escalated to MEDIUM and mapped to {_POLICY['MEDIUM']}"
        )
    else:
        reason = f"Mapped sensitivity {level} to {_POLICY[level]}"

    if CONFIG_FALLBACK:
        reason += " using fallback policy configuration"

    decision: SecurityDecision = {
        "security_mode": _POLICY[effective],
        "reason": reason,
        "is_fallback": CONFIG_FALLBACK or analyzer_fallback,
    }
    _LOGGER.info("Security mode selection: %s", reason)
    return decision


def select_security_mode(analysis_result: object) -> SecurityDecision:
    """Select a security mode. Never raises; any failure yields PQC_HYBRID."""
    try:
        return _select(analysis_result)
    except Exception as exc:  # noqa: BLE001
        _LOGGER.error(
            "Critical decision failure (%s); applying %s fallback.",
            type(exc).__name__,
            _FAIL_CLOSED_MODE,
        )
        return {
            "security_mode": _FAIL_CLOSED_MODE,
            "reason": "CRITICAL ERROR: Fail-closed fallback applied.",
            "is_fallback": True,
        }