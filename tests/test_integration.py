import pytest

from modules.decision_engine.decision import select_security_mode
from modules.sensitivity_analyzer import analyzer as analyzer_module
from modules.sensitivity_analyzer.analyzer import analyze_sensitivity


class StubModel:
    """Provide deterministic predictions for interface integration tests."""

    def __init__(self, prediction: str) -> None:
        self.prediction = prediction

    def predict(self, _texts: list[str]) -> list[str]:
        return [self.prediction]

    def predict_proba(self, _texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.8, 0.1]]


def _set_model(
    monkeypatch: pytest.MonkeyPatch,
    prediction: str,
) -> None:
    """Set a deterministic model for one analyzer call."""
    monkeypatch.setattr(analyzer_module, "model", StubModel(prediction))
    monkeypatch.setattr(analyzer_module, "ML_MODEL_AVAILABLE", True)


def test_integration_high_sensitivity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route an API-key regex finding through both module interfaces."""
    _set_model(monkeypatch, "LOW")

    analysis_result = analyze_sensitivity("Synthetic key: AKIA1234567890ABCDEF")
    security_decision = select_security_mode(analysis_result)

    assert analysis_result["sensitivity_level"] == "HIGH"
    assert "API_KEY" in analysis_result["matched_patterns"]
    assert security_decision["security_mode"] == "PQC_HYBRID"


def test_integration_medium_sensitivity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route an email classification through both module interfaces."""
    _set_model(monkeypatch, "MEDIUM")

    analysis_result = analyze_sensitivity("Contact test@example.com")
    security_decision = select_security_mode(analysis_result)

    assert analysis_result["sensitivity_level"] == "MEDIUM"
    assert "EMAIL" in analysis_result["matched_patterns"]
    assert security_decision["security_mode"] == "RSA_HYBRID"


def test_integration_low_sensitivity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route ordinary text through both module interfaces."""
    _set_model(monkeypatch, "LOW")

    analysis_result = analyze_sensitivity("Routine project notes for the team.")
    security_decision = select_security_mode(analysis_result)

    assert analysis_result["sensitivity_level"] == "LOW"
    assert analysis_result["matched_patterns"] == []
    assert security_decision["security_mode"] == "AES_ONLY"


def test_integration_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify empty text uses the analyzer fail-safe and PQC policy."""
    monkeypatch.setattr(analyzer_module, "ML_MODEL_AVAILABLE", False)

    analysis_result = analyze_sensitivity("")
    security_decision = select_security_mode(analysis_result)

    assert analysis_result["sensitivity_level"] == "HIGH"
    assert analysis_result["is_fallback"] is True
    assert security_decision["security_mode"] == "PQC_HYBRID"
