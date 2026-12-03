import hashlib
import hmac
import io
import json
import logging
import math
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypedDict

from .regex_detector import (
    PATTERN_SEVERITY,
    PatternLabel,
    PatternSeverity,
    detect_patterns,
)


Severity = Literal["LOW", "MEDIUM", "HIGH"]
SensitivityLevel = Literal["LOW", "MEDIUM", "HIGH", "UNKNOWN"]

# Anything longer is routed straight to the fail-safe HIGH result. This bounds
# regex and TF-IDF work (DoS) and is monotone: longer input can never go lower.
MAX_INPUT_CHARS = 100_000
MIN_ML_CONFIDENCE = 0.60
_REGEX_CONFIDENCE = 0.95
_FALLBACK_CONFIDENCE = 1.0
_SEVERITY_RANK: dict[str, int] = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


class SensitivityAnalysis(TypedDict):
    sensitivity_level: SensitivityLevel
    confidence_score: float
    matched_patterns: list[PatternLabel]
    ml_prediction: SensitivityLevel
    is_fallback: bool


class AnalyzerHealth(TypedDict):
    ml_available: bool
    degraded_reason: str | None
    model_hash_prefix: str | None
    sklearn_version: str | None


_LOGGER = logging.getLogger(__name__)
_MODEL_PATH = (
    Path(__file__).resolve().parent / "model" / "sensitivity_model.joblib"
).resolve()
_MODEL_HASH_PATH = _MODEL_PATH.with_suffix(".sha256")
_MODEL_META_PATH = _MODEL_PATH.with_name("model_meta.json")

model: Any = None
ML_MODEL_AVAILABLE = False
_DEGRADED_REASON: str | None = "model_not_initialized"
_MODEL_HASH_PREFIX: str | None = None
_SKLEARN_VERSION: str | None = None


class _ModelLoadError(Exception):
    """Expected model integrity or compatibility failure."""


def _initialize_model() -> None:
    """Reload model state; kept callable for isolated integrity tests."""
    global model, ML_MODEL_AVAILABLE, _DEGRADED_REASON
    global _MODEL_HASH_PREFIX, _SKLEARN_VERSION

    model = None
    ML_MODEL_AVAILABLE = False
    _DEGRADED_REASON = "model_not_initialized"
    _MODEL_HASH_PREFIX = None
    _SKLEARN_VERSION = None

    try:
        _SKLEARN_VERSION = package_version("scikit-learn")
        if not _MODEL_PATH.is_file():
            raise _ModelLoadError("model_file_missing")
        model_bytes = _MODEL_PATH.read_bytes()
        actual_hash = hashlib.sha256(model_bytes).hexdigest()
        _MODEL_HASH_PREFIX = actual_hash[:12]

        if not _MODEL_HASH_PATH.is_file():
            raise _ModelLoadError("model_hash_file_missing")

        expected_hash = _MODEL_HASH_PATH.read_text(encoding="ascii").strip()
        if len(expected_hash) != 64 or any(
            character not in "0123456789abcdefABCDEF" for character in expected_hash
        ):
            raise _ModelLoadError("model_hash_file_invalid")
        if not hmac.compare_digest(actual_hash, expected_hash.lower()):
            raise _ModelLoadError("model_hash_mismatch")

        if not _MODEL_META_PATH.is_file():
            raise _ModelLoadError("model_metadata_file_missing")
        try:
            metadata = json.loads(_MODEL_META_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            raise _ModelLoadError("model_metadata_invalid") from None
        if not isinstance(metadata, dict):
            raise _ModelLoadError("model_metadata_invalid")
        if metadata.get("sklearn_version") != _SKLEARN_VERSION:
            raise _ModelLoadError("sklearn_version_mismatch")

        # joblib uses pickle; do not deserialize until integrity and version checks pass.
        import joblib

        loaded_model = joblib.load(io.BytesIO(model_bytes))
        if not callable(getattr(loaded_model, "predict", None)):
            raise _ModelLoadError("model_artifact_invalid")
        if not callable(getattr(loaded_model, "predict_proba", None)):
            raise _ModelLoadError("model_artifact_invalid")
        model = loaded_model
        ML_MODEL_AVAILABLE = True
        _DEGRADED_REASON = None
    except _ModelLoadError as exc:
        _DEGRADED_REASON = str(exc)
        _LOGGER.warning(
            "Could not load sensitivity model (%s); ML fallback is enabled.",
            _DEGRADED_REASON,
        )
    except PackageNotFoundError:
        _DEGRADED_REASON = "scikit_learn_not_installed"
        _LOGGER.warning(
            "Could not load sensitivity model (%s); ML fallback is enabled.",
            _DEGRADED_REASON,
        )
    except Exception as exc:  # noqa: BLE001
        _DEGRADED_REASON = f"model_load_error:{type(exc).__name__}"
        _LOGGER.warning(
            "Could not load sensitivity model (%s); ML fallback is enabled.",
            _DEGRADED_REASON,
        )


_initialize_model()


def _clamp_conf(value: Any) -> float:
    """Convert confidence-like values to a finite float in the range [0, 1]."""
    try:
        confidence = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0

    if not math.isfinite(confidence):
        return 0.0
    return min(1.0, max(0.0, confidence))


def _max_severity(*severities: Severity) -> Severity:
    return max(severities, key=lambda severity: _SEVERITY_RANK[severity])


def _fail_safe_result(reason: str) -> SensitivityAnalysis:
    """Terminal safe state. Logs the reason only, never the input text."""
    _LOGGER.error("Sensitivity analysis fail-safe engaged: %s", reason)
    return {
        "sensitivity_level": "HIGH",
        "confidence_score": _FALLBACK_CONFIDENCE,
        "matched_patterns": [],
        "ml_prediction": "UNKNOWN",
        "is_fallback": True,
    }


def _regex_stage(
    text: str,
) -> tuple[list[PatternLabel], PatternSeverity | None, bool]:
    """Return (patterns, severity or None if clean, failed)."""
    try:
        patterns = detect_patterns(text)
        severities = {PATTERN_SEVERITY[pattern] for pattern in patterns}
    except Exception as exc:  # noqa: BLE001
        _LOGGER.error(
            "Regex sensitivity detection failed (%s); defaulting to HIGH.",
            type(exc).__name__,
        )
        return [], "HIGH", True

    if "HIGH" in severities:
        return patterns, "HIGH", False
    if "MEDIUM" in severities:
        return patterns, "MEDIUM", False
    return patterns, None, False


class _MlOutcome(NamedTuple):
    prediction: SensitivityLevel
    severity: Severity
    confidence: float
    degraded: bool


def _ml_degraded(reason: str) -> _MlOutcome:
    """FINDING A FIX: an unavailable/unusable ML stage contributes HIGH, never 'absent'."""
    _LOGGER.warning("ML stage degraded (%s); contributing HIGH.", reason)
    return _MlOutcome("UNKNOWN", "HIGH", _FALLBACK_CONFIDENCE, True)


def _ml_stage(text: str) -> _MlOutcome:
    if not ML_MODEL_AVAILABLE:
        return _ml_degraded("model unavailable")
    if model is None:
        return _ml_degraded("availability flag set but no model loaded")

    try:
        label = str(model.predict([text])[0])
        probabilities = model.predict_proba([text])[0]
        confidence = max(_clamp_conf(p) for p in probabilities)
    except Exception as exc:  # noqa: BLE001
        _LOGGER.error(
            "ML sensitivity prediction failed (%s); defaulting to HIGH.",
            type(exc).__name__,
        )
        return _MlOutcome("UNKNOWN", "HIGH", _FALLBACK_CONFIDENCE, True)

    if label not in _SEVERITY_RANK:
        return _ml_degraded("unrecognised class label")

    severity: Severity = label  # type: ignore[assignment]
    if confidence < MIN_ML_CONFIDENCE and _SEVERITY_RANK[severity] < _SEVERITY_RANK["MEDIUM"]:
        severity = "MEDIUM"
    return _MlOutcome(label, severity, confidence, False)  # type: ignore[arg-type]


def _analyze(text: Any) -> SensitivityAnalysis:
    if not isinstance(text, str):
        return _fail_safe_result("non-string input")
    if len(text) > MAX_INPUT_CHARS:
        return _fail_safe_result("input exceeds MAX_INPUT_CHARS")

    matched_patterns, regex_severity, regex_failed = _regex_stage(text)
    ml = _ml_stage(text)

    # Exact max over detectors. A clean regex result is a successful LOW;
    # an unavailable ML stage is HIGH. No detector can lower another.
    sensitivity_level = _max_severity(regex_severity or "LOW", ml.severity)

    regex_drives = (
        regex_severity is not None
        and _SEVERITY_RANK[regex_severity] >= _SEVERITY_RANK[ml.severity]
    )
    if regex_drives:
        confidence_score = _FALLBACK_CONFIDENCE if ml.degraded else _REGEX_CONFIDENCE
    elif ml.degraded:
        confidence_score = _FALLBACK_CONFIDENCE
    else:
        confidence_score = ml.confidence

    return {
        "sensitivity_level": sensitivity_level,
        "confidence_score": _clamp_conf(confidence_score),
        "matched_patterns": matched_patterns,
        "ml_prediction": ml.prediction,
        "is_fallback": ml.degraded or regex_failed,
    }


def analyze_sensitivity(text: str) -> SensitivityAnalysis:
    """Classify text. Never raises: any failure returns the HIGH fail-safe."""
    try:
        return _analyze(text)
    except Exception as exc:  # noqa: BLE001
        return _fail_safe_result(f"unexpected {type(exc).__name__}")


def get_analyzer_health() -> AnalyzerHealth:
    """Return model availability details without exposing analyzed text."""
    return {
        "ml_available": ML_MODEL_AVAILABLE,
        "degraded_reason": _DEGRADED_REASON,
        "model_hash_prefix": _MODEL_HASH_PREFIX,
        "sklearn_version": _SKLEARN_VERSION,
    }