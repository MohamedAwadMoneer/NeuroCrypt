from pprint import pprint

from modules.decision_engine.decision import select_security_mode
from modules.sensitivity_analyzer.analyzer import analyze_sensitivity


def main() -> None:
    """Demonstrate the analyzer-to-decision-engine integration."""
    sample_text = "Demo-only test credential: password=Fake-Demo-Secret-123"

    analysis_result = analyze_sensitivity(sample_text)
    security_decision = select_security_mode(analysis_result)

    print("Sensitivity analysis:")
    pprint(analysis_result, sort_dicts=False)
    print("\nSecurity decision:")
    pprint(security_decision, sort_dicts=False)


if __name__ == "__main__":
    main()
