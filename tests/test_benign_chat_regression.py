import pytest

from modules.sensitivity_analyzer.analyzer import analyze_sensitivity


@pytest.mark.parametrize(
    "text",
    [
        "Thanks for your help yesterday, much appreciated.",
        "Thanks for reviewing the draft; I appreciate it.",
        "Hi team, hope your morning is going well.",
        "I enjoyed our conversation today; thanks again.",
        "The meeting notes look good, see you soon.",
        "شكرًا على مساعدتك، كان ذلك مفيدًا.",
        "صباح الخير، أتمنى لكم يومًا سعيدًا.",
        "وصلتني الملاحظات، شكرًا للجميع.",
    ],
)
def test_polite_chat_messages_are_never_high(text: str) -> None:
    result = analyze_sensitivity(text)

    assert result["sensitivity_level"] in {"LOW", "MEDIUM"}
