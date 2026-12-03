import random
import string
from time import perf_counter

import pytest
from hypothesis import example, given, settings, strategies as st

from modules.sensitivity_analyzer import regex_detector
from modules.sensitivity_analyzer.regex_detector import (
    PATTERN_SEVERITY,
    detect_patterns,
)


def _reference_card_candidate_is_valid(candidate: str) -> bool:
    groups = [
        group
        for group in regex_detector._CARD_SEPARATOR_RE.split(candidate)
        if group
    ]
    for start in range(len(groups)):
        digits = ""
        for end in range(start, len(groups)):
            digits += "".join(
                character for character in groups[end] if character.isdigit()
            )
            if len(digits) > 19:
                break
            if 13 <= len(digits) <= 19 and regex_detector._passes_luhn(digits):
                return True
    return False


def _reference_overlaps_any(
    span: tuple[int, int],
    spans: list[tuple[int, int]],
) -> bool:
    start, end = span
    return any(
        start < other_end and end > other_start
        for other_start, other_end in spans
    )


def _reference_detect_patterns(text: str) -> list[str]:
    """Pre-optimization reference for the CREDIT_CARD and PHONE_NUMBER paths."""
    if not isinstance(text, str) or not text:
        return []

    text = regex_detector._normalize(text)
    found: set[str] = set()
    card_matches = list(regex_detector._CREDIT_CARD_RE.finditer(text))
    card_spans = [match.span() for match in card_matches]
    if any(
        _reference_card_candidate_is_valid(match.group())
        for match in card_matches
    ):
        found.add("CREDIT_CARD")

    for phone_re in (
        regex_detector._PHONE_NUMBER_RE,
        regex_detector._EG_MOBILE_RE,
        regex_detector._E164_RE,
    ):
        if any(
            not _reference_overlaps_any(match.span(), card_spans)
            for match in phone_re.finditer(text)
        ):
            found.add("PHONE_NUMBER")
            break

    return [
        label
        for label in ("CREDIT_CARD", "PHONE_NUMBER")
        if label in found
    ]


@pytest.mark.parametrize(
    "text",
    [
        "the admin login is bob and the pass is correct horse battery staple",
        "my password is hunter2",
        "كلمة السر هي Tr0ub4dor&3",
        "الباسورد بتاعي 12345abc",
        "كلمة المرور هو ١٢٣٤٥abc",
        "الرقم السري = 12345abc",
        "الرقم السري بتاع الخزنة هو 12345678",
    ],
)
def test_natural_language_passwords_are_detected(text: str) -> None:
    assert "PASSWORD" in detect_patterns(text)


def test_password_negatives_are_not_detected() -> None:
    for text in (
        "password policy requires 12 characters",
        "forgot password?",
        "passwords are hashed",
    ):
        assert "PASSWORD" not in detect_patterns(text)


@pytest.mark.parametrize(
    "text",
    [
        "IBAN GB82WEST12345698765432",
        "IBAN: GB82 WEST 1234 5698 7654 32",
    ],
)
def test_valid_iban_is_detected(text: str) -> None:
    assert "IBAN" in detect_patterns(text)
    assert PATTERN_SEVERITY["IBAN"] == "HIGH"


def test_invalid_iban_checksum_is_not_detected() -> None:
    assert "IBAN" not in detect_patterns("IBAN GB82WEST12345698765433")


def test_natural_language_password_masks_remain_exempt() -> None:
    assert "PASSWORD" not in detect_patterns("my password is ********")
    assert "PASSWORD" not in detect_patterns("كلمة السر هي [REDACTED]")
    assert "PASSWORD" not in detect_patterns("الرقم السري بتاع الخزنة هو ********")


@settings(max_examples=5, deadline=None)
@given(seed=st.integers(min_value=0, max_value=2**32 - 1))
def test_random_100k_text_never_raises_within_100ms(seed: int) -> None:
    text = "".join(random.Random(seed).choices(string.printable, k=100_000))
    started = perf_counter()
    detected = detect_patterns(text)
    elapsed = perf_counter() - started

    assert isinstance(detected, list)
    assert elapsed < 0.1


_CARD_PHONE_HEAVY_TEXT = st.text(
    alphabet=st.sampled_from("0123456789 .-"),
    max_size=256,
)
_CARD_PHONE_MIXED_TEXT = st.text(
    alphabet=st.sampled_from("0123456789 .-+()abcXYZ"),
    max_size=256,
)


@example("4111111111111111")
@example("4111 1111 1111 1111")
@example("4111 1111 1111 1112")
@example("+1 (202) 555-0147")
@settings(max_examples=300, deadline=None, derandomize=True)
@given(text=st.one_of(_CARD_PHONE_HEAVY_TEXT, _CARD_PHONE_MIXED_TEXT))
def test_card_and_phone_labels_match_reference(text: str) -> None:
    labels = {"CREDIT_CARD", "PHONE_NUMBER"}
    actual = [label for label in detect_patterns(text) if label in labels]

    assert actual == _reference_detect_patterns(text)


@pytest.mark.parametrize(
    ("case", "text"),
    [
        ("digits-spaces", "1 " * 50_000),
        ("digits-dashes", "1-" * 50_000),
        ("two-digits-spaces", "12 " * 33_000),
        ("card-groups", "4111 " * 20_000),
        ("password-words", "password " * 11_000),
    ],
    ids=[
        "digits-spaces",
        "digits-dashes",
        "two-digits-spaces",
        "card-groups",
        "password-words",
    ],
)
def test_worst_case_inputs_complete_under_500ms(case: str, text: str) -> None:
    started = perf_counter()
    detect_patterns(text)
    elapsed_ms = (perf_counter() - started) * 1000
    print(f"{case}: {elapsed_ms:.2f} ms")

    assert elapsed_ms < 500
