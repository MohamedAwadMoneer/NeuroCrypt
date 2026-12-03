from collections.abc import Sequence

from modules.sensitivity_analyzer.evaluate_model import (
    apply_confidence_floor,
    combine_regex_and_ml,
)
from modules.sensitivity_analyzer.train_model import (
    grouped_stratified_split,
    load_dataset,
    normalize_template,
)


def _groups_for(indices: Sequence[int], groups: Sequence[str]) -> set[str]:
    return {groups[index] for index in indices}


def test_grouped_split_is_stratified_and_template_disjoint() -> None:
    data = load_dataset()
    train, validation, test, groups = grouped_stratified_split(data)

    assert (len(train), len(validation), len(test)) == (720, 240, 240)
    train_groups = _groups_for(train, groups)
    validation_groups = _groups_for(validation, groups)
    test_groups = _groups_for(test, groups)
    assert train_groups.isdisjoint(validation_groups)
    assert train_groups.isdisjoint(test_groups)
    assert validation_groups.isdisjoint(test_groups)


def test_template_normalization_replaces_emails_and_digits() -> None:
    first = normalize_template("Email alex7@example.test at 202-555-0147.")
    second = normalize_template("Email casey@example.test at 303-555-9912.")

    assert first == second


def test_template_normalization_replaces_multword_secret_values() -> None:
    first = normalize_template("password is correct horse battery staple")
    second = normalize_template("password is synthetic training phrase")

    assert first == second


def test_confidence_floor_only_escalates_low_predictions() -> None:
    adjusted = apply_confidence_floor(
        ["LOW", "LOW", "MEDIUM", "HIGH"],
        [0.39, 0.40, 0.01, 0.01],
        0.40,
    )

    assert adjusted.tolist() == ["MEDIUM", "LOW", "MEDIUM", "HIGH"]


def test_regex_and_ml_composition_never_downgrades_regex_severity() -> None:
    combined = combine_regex_and_ml(
        [
            "Contact qa@example.test about the agenda.",
            "password=DemoOnly!42",
            "Plain meeting notes.",
        ],
        ["LOW", "LOW", "HIGH"],
    )

    assert combined.tolist() == ["MEDIUM", "HIGH", "HIGH"]
