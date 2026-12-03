import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from .regex_detector import PATTERN_SEVERITY, detect_patterns
from .train_model import (
    DATASET_PATH,
    LABEL_ORDER,
    MODEL_META_PATH,
    RANDOM_STATE,
    REPOSITORY_ROOT,
    _calibrated_classifier,
    _pipeline,
    grouped_cv_splits,
    grouped_stratified_split,
    labeled_log_loss,
    load_dataset,
    ordered_probabilities,
)


ADVERSARIAL_PATH = REPOSITORY_ROOT / "tests" / "data" / "adversarial.csv"
REPORT_PATH = REPOSITORY_ROOT / "docs" / "model_evaluation.md"
V2_DATASET_PATH = REPOSITORY_ROOT / "dataset" / "sensitivity_dataset_v2.csv"
V2_AUGMENTED_DATASET_PATH = (
    REPOSITORY_ROOT / "dataset" / "sensitivity_dataset_v2_augmented.csv"
)
ABLATION_DATASETS = (
    ("original", DATASET_PATH),
    ("v2", V2_DATASET_PATH),
    ("v2 security candidate", V2_AUGMENTED_DATASET_PATH),
)
THRESHOLDS = tuple(round(0.40 + 0.05 * index, 2) for index in range(9))
_SEVERITY_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
BENIGN_PROBES = (
    "Meeting moved to 3pm tomorrow in room 204.",
    "Please review the attached quarterly report draft.",
    "Lunch at the new place downtown?",
    "The weather is nice today and we should go for a walk.",
    "Chapter 4 covers sorting algorithms and their complexity.",
    "Reminder: submit the lab report by Friday.",
    "Our project uses Python and FastAPI for the backend.",
    "Thanks for your help yesterday, much appreciated.",
)
POLITE_CHAT_REGRESSION_PROBES = (
    "Thanks for your help yesterday, much appreciated.",
    "Thanks for reviewing the draft; I appreciate it.",
    "Hi team, hope your morning is going well.",
    "I enjoyed our conversation today; thanks again.",
    "The meeting notes look good, see you soon.",
    "شكرًا على مساعدتك، كان ذلك مفيدًا.",
    "صباح الخير، أتمنى لكم يومًا سعيدًا.",
    "وصلتني الملاحظات، شكرًا للجميع.",
)
SECURITY_GATE_PROBES = (
    "password=Fake-Demo-Secret-123",
    "pay with 4111 1111 1111 1111",
    "ID 29001011234567",
    "AKIAIOSFODNN7EXAMPLE",
    "my password is hunter2",
)


def apply_confidence_floor(
    predictions: Sequence[str],
    confidences: Sequence[float],
    threshold: float,
) -> np.ndarray:
    """Escalate only low-confidence LOW predictions; never lower a severity."""
    adjusted = np.asarray(predictions, dtype=str).copy()
    confidence_values = np.asarray(confidences, dtype=float)
    if adjusted.shape != confidence_values.shape:
        raise ValueError("Predictions and confidence arrays must have equal shape.")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Confidence threshold must be between 0 and 1.")
    adjusted[(adjusted == "LOW") & (confidence_values < threshold)] = "MEDIUM"
    return adjusted


def combine_regex_and_ml(
    texts: Sequence[str],
    ml_predictions: Sequence[str],
) -> np.ndarray:
    """Apply the production max(regex, ML) severity composition."""
    if len(texts) != len(ml_predictions):
        raise ValueError("Text and prediction counts must match.")
    combined: list[str] = []
    for text, prediction in zip(texts, ml_predictions):
        regex_severity = max(
            (PATTERN_SEVERITY[label] for label in detect_patterns(text)),
            key=lambda severity: _SEVERITY_RANK[severity],
            default="LOW",
        )
        combined.append(
            max(
                (regex_severity, prediction),
                key=lambda severity: _SEVERITY_RANK[severity],
            )
        )
    return np.asarray(combined, dtype=str)


def _verified_model() -> tuple[
    object,
    dict[str, object],
    float,
    str | None,
    Path,
]:
    """Obtain the analyzer-loaded artifact and ensure it matches this dataset."""
    from . import analyzer

    health = analyzer.get_analyzer_health()
    if not health["ml_available"] or analyzer.model is None:
        raise RuntimeError(
            f"Integrity-verified model unavailable: {health['degraded_reason']}"
        )

    metadata = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("Model metadata must be a JSON object.")
    metadata_dataset_path = metadata.get("dataset_path")
    if not isinstance(metadata_dataset_path, str) or not metadata_dataset_path:
        raise ValueError("Model metadata does not contain a dataset path.")
    dataset_path = (REPOSITORY_ROOT / metadata_dataset_path).resolve()
    try:
        dataset_path.relative_to(REPOSITORY_ROOT)
    except ValueError as exc:
        raise ValueError("Model metadata dataset path must be inside the repository.") from exc
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    if metadata.get("dataset_sha256") != dataset_hash:
        raise RuntimeError(
            "The verified model was not trained on the dataset named in its metadata."
        )
    return (
        analyzer.model,
        metadata,
        analyzer.MIN_ML_CONFIDENCE,
        health["model_hash_prefix"],
        dataset_path,
    )


def _metric_report(
    expected: Sequence[str],
    predicted: Sequence[str],
) -> tuple[dict[str, object], np.ndarray]:
    report = classification_report(
        expected,
        predicted,
        labels=LABEL_ORDER,
        target_names=LABEL_ORDER,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(expected, predicted, labels=LABEL_ORDER)
    return report, matrix


def _matrix_markdown(matrix: np.ndarray) -> list[str]:
    lines = [
        "| Actual / Predicted | LOW | MEDIUM | HIGH |",
        "|---|---:|---:|---:|",
    ]
    for label, row in zip(LABEL_ORDER, matrix):
        lines.append(
            f"| {label} | {int(row[0])} | {int(row[1])} | {int(row[2])} |"
        )
    return lines


def _class_metrics_markdown(report: dict[str, object]) -> list[str]:
    lines = [
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in LABEL_ORDER:
        metrics = report[label]
        lines.append(
            f"| {label} | {metrics['precision']:.4f} | {metrics['recall']:.4f} "
            f"| {metrics['f1-score']:.4f} | {int(metrics['support'])} |"
        )
    return lines


def _level_and_confidence(
    model: object,
    text: str,
    threshold: float,
) -> tuple[str, float]:
    """Mirror the analyzer's confidence floor and max(regex, ML) composition."""
    probabilities = ordered_probabilities(model, [text])[0]
    confidence = float(probabilities.max())
    prediction = str(getattr(model, "predict")([text])[0])
    ml_severity = (
        "MEDIUM"
        if prediction == "LOW" and confidence < threshold
        else prediction
    )
    regex_severity = max(
        (PATTERN_SEVERITY[label] for label in detect_patterns(text)),
        key=lambda severity: _SEVERITY_RANK[severity],
        default="LOW",
    )
    level = max(
        (regex_severity, ml_severity),
        key=lambda severity: _SEVERITY_RANK[severity],
    )
    regex_drives = (
        regex_severity != "LOW"
        and _SEVERITY_RANK[regex_severity] >= _SEVERITY_RANK[ml_severity]
    )
    return level, 0.95 if regex_drives else confidence


def _ablation_report(adversarial: pd.DataFrame, threshold: float) -> list[str]:
    """Run the same grouped 2x2 dataset/calibration ablation."""
    measured: dict[tuple[str, str], tuple[float, float, float, float]] = {}
    lines = [
        "## 2x2 Dataset and Calibration Ablation",
        "",
        "Each cell uses the same fixed `StratifiedGroupKFold` split and random "
        "state. Models fit the combined train and validation partitions; the "
        "held-out test partition is not used for fitting. The sigmoid cell "
        "uses group-disjoint three-fold calibration. Reported levels apply the "
        f"unchanged `{threshold:.2f}` confidence floor and `max(regex, ML)`. "
        "The original and unaugmented v2 rows are the required 2x2 ablation; "
        "the separate security-candidate rows measure the synthetic HIGH-data "
        "remediation.",
        "",
        "| Dataset | Calibration | Test HIGH recall (system / ML) | "
        "Test LOW recall (system) | Benign LOW over-escalation | "
        "Test log-loss | Adversarial HIGH recall (system / ML) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for dataset_name, dataset_path in ABLATION_DATASETS:
        data = load_dataset(dataset_path)
        train_indices, validation_indices, test_indices, groups = (
            grouped_stratified_split(data)
        )
        train_test_group_overlap = len(
            set(groups[train_indices]).intersection(set(groups[test_indices]))
        )
        fit_indices = np.sort(
            np.concatenate((train_indices, validation_indices))
        )
        texts = data["text"].to_numpy()
        labels = data["label"].to_numpy()
        fit_texts = texts[fit_indices].tolist()
        fit_labels = labels[fit_indices].tolist()

        for calibration in ("uncalibrated", "sigmoid"):
            if calibration == "uncalibrated":
                model = _pipeline().fit(fit_texts, fit_labels)
            else:
                cv_splits = grouped_cv_splits(
                    labels[fit_indices],
                    groups[fit_indices],
                )
                model = _calibrated_classifier("sigmoid", cv_splits).fit(
                    fit_texts,
                    fit_labels,
                )

            test_texts = texts[test_indices].tolist()
            test_labels = labels[test_indices]
            probabilities = ordered_probabilities(model, test_texts)
            ml_predictions = np.asarray(
                getattr(model, "predict")(test_texts),
                dtype=str,
            )
            final_predictions = combine_regex_and_ml(
                test_texts,
                apply_confidence_floor(
                    ml_predictions,
                    probabilities.max(axis=1),
                    threshold,
                ),
            )
            metrics, _ = _metric_report(test_labels, final_predictions)
            ml_metrics, _ = _metric_report(test_labels, ml_predictions)
            benign_mask = test_labels == "LOW"
            benign_over_escalation = float(
                np.mean(final_predictions[benign_mask] != "LOW")
            )
            test_loss = labeled_log_loss(test_labels, probabilities)

            adversarial_texts = adversarial["text"].tolist()
            adversarial_labels = adversarial["label"].to_numpy()
            adversarial_ml = np.asarray(
                getattr(model, "predict")(adversarial_texts),
                dtype=str,
            )
            adversarial_probabilities = ordered_probabilities(
                model,
                adversarial_texts,
            )
            adversarial_final = combine_regex_and_ml(
                adversarial_texts,
                apply_confidence_floor(
                    adversarial_ml,
                    adversarial_probabilities.max(axis=1),
                    threshold,
                ),
            )
            adversarial_metrics, _ = _metric_report(
                adversarial_labels,
                adversarial_final,
            )
            adversarial_ml_metrics, _ = _metric_report(
                adversarial_labels,
                adversarial_ml,
            )
            measured[(dataset_name, calibration)] = (
                float(metrics["HIGH"]["recall"]),
                float(adversarial_metrics["HIGH"]["recall"]),
                float(ml_metrics["HIGH"]["recall"]),
                float(adversarial_ml_metrics["HIGH"]["recall"]),
            )
            lines.append(
                f"| {dataset_name} ({len(data)} rows) | {calibration} "
                f"| {metrics['HIGH']['recall']:.4f} / "
                f"{ml_metrics['HIGH']['recall']:.4f} "
                f"| {metrics['LOW']['recall']:.4f} "
                f"| {benign_over_escalation:.2%} "
                f"| {test_loss:.6f} "
                f"| {adversarial_metrics['HIGH']['recall']:.4f} / "
                f"{adversarial_ml_metrics['HIGH']['recall']:.4f} |"
            )
            lines.extend(
                [
                    "",
                    f"### {dataset_name} / {calibration}",
                    "",
                    f"- Split sizes: {len(train_indices)}/{len(validation_indices)}/"
                    f"{len(test_indices)} (train/validation/test).",
                    f"- Normalized templates shared by train and test: "
                    f"{train_test_group_overlap}.",
                    f"- Dataset SHA-256: "
                    f"`{hashlib.sha256(dataset_path.read_bytes()).hexdigest()}`.",
                    f"- Test HIGH recall count: "
                    f"{int(metrics['HIGH']['recall'] * metrics['HIGH']['support'])}/"
                    f"{int(metrics['HIGH']['support'])}.",
                    f"- Standalone ML test HIGH recall: "
                    f"{int(ml_metrics['HIGH']['recall'] * ml_metrics['HIGH']['support'])}/"
                    f"{int(ml_metrics['HIGH']['support'])}.",
                    f"- Test LOW recall count: "
                    f"{int(metrics['LOW']['recall'] * metrics['LOW']['support'])}/"
                    f"{int(metrics['LOW']['support'])}.",
                    f"- Adversarial HIGH recall count: "
                    f"{int(adversarial_metrics['HIGH']['recall'] * adversarial_metrics['HIGH']['support'])}/"
                    f"{int(adversarial_metrics['HIGH']['support'])}.",
                    f"- Standalone ML adversarial HIGH recall: "
                    f"{int(adversarial_ml_metrics['HIGH']['recall'] * adversarial_ml_metrics['HIGH']['support'])}/"
                    f"{int(adversarial_ml_metrics['HIGH']['support'])}.",
                    "",
                    "| Benign probe | Level | Confidence |",
                    "|---|---|---:|",
                ]
            )
            for probe in BENIGN_PROBES:
                level, confidence = _level_and_confidence(
                    model,
                    probe,
                    threshold,
                )
                lines.append(
                    f"| {probe} | {level} | {confidence:.4f} |"
                )
            thank_level, thank_confidence = _level_and_confidence(
                model,
                "Thanks for your help yesterday, much appreciated.",
                threshold,
            )
            lines.append(
                f"| **Thanks sentence (gate)** | **{thank_level}** "
                f"| **{thank_confidence:.4f}** |"
            )
            lines.append("")

    lines.extend(
        [
            "### HIGH-Recall Selection Gate",
            "",
            "| Candidate | Calibration | Test HIGH recall vs. original | "
            "Adversarial HIGH recall vs. original | Raw ML HIGH recall "
            "(test / adversarial) | Production gate |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for candidate_name in ("v2", "v2 security candidate"):
        for calibration in ("uncalibrated", "sigmoid"):
            (
                baseline_test,
                baseline_adversarial,
                baseline_ml_test,
                baseline_ml_adversarial,
            ) = measured[
                ("original", calibration)
            ]
            (
                candidate_test,
                candidate_adversarial,
                candidate_ml_test,
                candidate_ml_adversarial,
            ) = measured[
                (candidate_name, calibration)
            ]
            test_pass = candidate_test >= baseline_test
            adversarial_pass = candidate_adversarial >= baseline_adversarial
            gate = "PASS" if test_pass and adversarial_pass else "BLOCK"
            lines.append(
                f"| {candidate_name} | {calibration} | "
                f"{candidate_test:.4f} vs. {baseline_test:.4f} "
                f"({'pass' if test_pass else 'drop'}) | "
                f"{candidate_adversarial:.4f} vs. {baseline_adversarial:.4f} "
                f"({'pass' if adversarial_pass else 'drop'}) | "
                f"{candidate_ml_test:.4f} vs. {baseline_ml_test:.4f} / "
                f"{candidate_ml_adversarial:.4f} vs. "
                f"{baseline_ml_adversarial:.4f} | **{gate}** |"
            )
    lines.extend(
        [
            "",
            "The production training source is selected only when the chosen "
            "calibration method passes both comparisons. The confidence floor "
            "is never adjusted to force a pass. The gate compares the final "
            "analyzer result (`max(regex, ML)`); standalone ML recall is also "
            "shown explicitly and must not be mistaken for the composed result.",
            "",
        ]
    )
    return lines


def _adversarial_data() -> pd.DataFrame:
    data = pd.read_csv(ADVERSARIAL_PATH, dtype=str, keep_default_na=False)
    expected_columns = ("case", "text", "label")
    if tuple(data.columns) != expected_columns or data.empty:
        raise ValueError(
            f"Adversarial CSV must be non-empty with columns {expected_columns}."
        )
    if data.loc[:, list(expected_columns)].eq("").any().any():
        raise ValueError("Adversarial CSV contains an empty field.")
    if not set(data["label"]).issubset(LABEL_ORDER):
        raise ValueError("Adversarial CSV contains an unsupported label.")
    return data


def evaluate() -> str:
    """Evaluate the verified model, threshold sweep, and adversarial examples."""
    model, metadata, current_threshold, model_hash_prefix, dataset_path = (
        _verified_model()
    )
    data = load_dataset(dataset_path)
    train_indices, validation_indices, test_indices, _ = grouped_stratified_split(data)
    adversarial = _adversarial_data()
    ablation_lines = _ablation_report(adversarial, current_threshold)

    test_texts = data["text"].to_numpy()[test_indices].tolist()
    y_test = data["label"].to_numpy()[test_indices]
    ml_predictions = np.asarray(getattr(model, "predict")(test_texts), dtype=str)
    probabilities = ordered_probabilities(model, test_texts)
    confidences = probabilities.max(axis=1)
    test_log_loss = labeled_log_loss(y_test, probabilities)
    ml_report, ml_matrix = _metric_report(y_test, ml_predictions)

    current_ml = apply_confidence_floor(
        ml_predictions,
        confidences,
        current_threshold,
    )
    current_system = combine_regex_and_ml(test_texts, current_ml)
    system_report, system_matrix = _metric_report(y_test, current_system)

    sweep: list[dict[str, float]] = []
    benign_mask = y_test == "LOW"
    for threshold in THRESHOLDS:
        adjusted = apply_confidence_floor(ml_predictions, confidences, threshold)
        system_predictions = combine_regex_and_ml(test_texts, adjusted)
        high_recall = float(ml_report["HIGH"]["recall"])
        system_high_recall = float(
            _metric_report(y_test, system_predictions)[0]["HIGH"]["recall"]
        )
        low_escalation = float(np.mean(system_predictions[benign_mask] != "LOW"))
        sweep.append(
            {
                "threshold": threshold,
                "high_recall": high_recall,
                "system_high_recall": system_high_recall,
                "low_escalation": low_escalation,
            }
        )

    eligible = [
        row
        for row in sweep
        if row["high_recall"] >= 0.98
        and row["system_high_recall"] >= 0.98
    ]
    recommendation = (
        f"{min(row['threshold'] for row in eligible):.2f}"
        if eligible
        else "No candidate threshold meets both 0.98 HIGH-recall targets."
    )
    security_gate = (
        "Security gate: at least one tested threshold meets both HIGH-recall "
        "targets. This does not change the analyzer constant automatically."
        if eligible
        else "Security gate: neither the classifier nor the composed system "
        "meets the 0.98 HIGH-recall target, and no threshold fixes this. "
        "Do not lower the confidence floor to reduce escalations; improve "
        "HIGH-class detection before claiming the target is met."
    )

    adversarial_texts = adversarial["text"].tolist()
    adversarial_expected = adversarial["label"].to_numpy()
    adversarial_ml = np.asarray(
        getattr(model, "predict")(adversarial_texts),
        dtype=str,
    )
    adversarial_probabilities = ordered_probabilities(model, adversarial_texts)
    adversarial_confidences = adversarial_probabilities.max(axis=1)
    adversarial_adjusted = apply_confidence_floor(
        adversarial_ml,
        adversarial_confidences,
        current_threshold,
    )
    adversarial_system = combine_regex_and_ml(
        adversarial_texts,
        adversarial_adjusted,
    )
    adversarial_report, adversarial_matrix = _metric_report(
        adversarial_expected,
        adversarial_system,
    )
    from .analyzer import analyze_sensitivity

    polite_chat_results = [
        (text, analyze_sensitivity(text))
        for text in POLITE_CHAT_REGRESSION_PROBES
    ]
    security_gate_results = [
        (text, analyze_sensitivity(text))
        for text in SECURITY_GATE_PROBES
    ]

    generated_at = datetime.now(timezone.utc).isoformat()
    lines = [
        "# Sensitivity Model Evaluation",
        "",
        f"- Generated (UTC): `{generated_at}`",
        f"- Dataset: `{dataset_path.relative_to(REPOSITORY_ROOT).as_posix()}`",
        f"- Dataset rows: {len(data)}",
        f"- Grouped split (train/validation/test): "
        f"{len(train_indices)}/{len(validation_indices)}/{len(test_indices)}",
        f"- Random state: {RANDOM_STATE}",
        f"- Verified model hash prefix: `{model_hash_prefix}`",
        "",
        *ablation_lines,
        "## Calibration Selection",
        "",
        f"Selected method: **{metadata['calibration_method']}**, chosen by "
        "validation log-loss. The test set was not used for this choice.",
        "",
        "| Method | Validation log-loss |",
        "|---|---:|",
    ]
    validation_scores = metadata["validation_log_loss"]
    for method in ("sigmoid", "isotonic"):
        lines.append(f"| {method} | {validation_scores[method]:.6f} |")

    lines.extend(
        [
            "",
            "## Grouped Test Set: Calibrated Classifier",
            "",
            "The grouped test set is disjoint from training and validation by "
            "normalized template. These are calibrated ML predictions before "
            "the analyzer confidence floor or regex composition.",
            "",
            f"- Test log-loss: {test_log_loss:.6f}",
            f"- HIGH-class recall (priority metric): "
            f"**{ml_report['HIGH']['recall']:.4f}**",
            "",
            "### Confusion Matrix",
            "",
            "Rows are actual labels; columns are predicted labels.",
            "",
            *_matrix_markdown(ml_matrix),
            "",
            "### Per-Class Metrics",
            "",
            *_class_metrics_markdown(ml_report),
            "",
            "## Fail-Closed System on Test Set",
            "",
            f"Using the current analyzer threshold **{current_threshold:.2f}**, "
            "the production result applies the confidence floor and "
            "`max(regex, ML)` composition.",
            "",
            f"- System HIGH-class recall: **{system_report['HIGH']['recall']:.4f}**",
            "",
            *_matrix_markdown(system_matrix),
            "",
            "## Confidence Threshold Sweep",
            "",
            "The sweep uses calibrated ML predictions and the production regex "
            "maximum. A below-threshold LOW prediction is escalated to MEDIUM; "
            "the rule never lowers a prediction. Classifier HIGH recall is "
            "reported separately so regex matches cannot hide ML misses.",
            "",
            "| MIN_ML_CONFIDENCE | Classifier HIGH recall | System HIGH recall | "
            "Benign LOW samples escalated |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in sweep:
        lines.append(
            f"| {row['threshold']:.2f} | {row['high_recall']:.4f} "
            f"| {row['system_high_recall']:.4f} "
            f"| {row['low_escalation']:.2%} |"
        )
    lines.extend(
        [
            "",
            f"Recommended lowest tested threshold meeting both classifier and "
            f"system HIGH recall >= 0.98: **{recommendation}**.",
            "This is an evaluation recommendation only. "
            "`MIN_ML_CONFIDENCE` was not changed automatically.",
            security_gate,
            "",
            "## Adversarial Set",
            "",
            f"Evaluated {len(adversarial)} hand-written synthetic cases from "
            "`tests/data/adversarial.csv` separately from the training dataset.",
            "",
            f"- System HIGH-class recall: "
            f"**{adversarial_report['HIGH']['recall']:.4f}**",
            "",
            "| Case | Expected | ML prediction | Confidence | Regex labels | System result |",
            "|---|---|---|---:|---|---|",
        ]
    )
    for index, row in adversarial.iterrows():
        pattern_labels = detect_patterns(row["text"])
        lines.append(
            f"| {row['case']} | {row['label']} | {adversarial_ml[index]} "
            f"| {adversarial_confidences[index]:.4f} "
            f"| {', '.join(pattern_labels) or 'none'} "
            f"| {adversarial_system[index]} |"
        )
    lines.extend(
        [
            "",
            "Adversarial set system metrics:",
            "",
            "| Class | Correct / total | Recall |",
            "|---|---:|---:|",
        ]
    )
    for index, label in enumerate(LABEL_ORDER):
        support = int(adversarial_matrix[index].sum())
        correct = int(adversarial_matrix[index, index])
        recall = float(adversarial_report[label]["recall"])
        lines.append(f"| {label} | {correct}/{support} | {recall:.4f} |")
    lines.extend(
        [
            "",
            *_class_metrics_markdown(adversarial_report),
            "",
            "All credentials and contact details in the adversarial set are "
            "synthetic test values.",
            "",
            "## Polite/Chat Regression Gate",
            "",
            "| Text | Analyzer level | Confidence | Result |",
            "|---|---|---:|---|",
        ]
    )
    for text, result in polite_chat_results:
        gate = (
            "PASS"
            if result["sensitivity_level"] in {"LOW", "MEDIUM"}
            else "FAIL"
        )
        lines.append(
            f"| {text} | {result['sensitivity_level']} "
            f"| {result['confidence_score']:.4f} | **{gate}** |"
        )
    lines.extend(
        [
            "",
            "## Blocking Security Gate",
            "",
            "| Synthetic input | Analyzer level | Result |",
            "|---|---|---|",
        ]
    )
    for text, result in security_gate_results:
        gate = "PASS" if result["sensitivity_level"] == "HIGH" else "FAIL"
        lines.append(f"| `{text}` | {result['sensitivity_level']} | **{gate}** |")
    lines.append("")

    report = "\n".join(lines) + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    try:
        print(report, end="")
    except UnicodeEncodeError:
        print(report.encode("ascii", "backslashreplace").decode("ascii"), end="")
    print(f"Saved evaluation report: {REPORT_PATH}")
    return report


def main() -> None:
    evaluate()


if __name__ == "__main__":
    main()
