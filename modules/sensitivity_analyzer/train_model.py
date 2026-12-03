import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline


LABEL_ORDER = ("LOW", "MEDIUM", "HIGH")
LOG_LOSS_LABEL_ORDER = tuple(sorted(LABEL_ORDER))
EXPECTED_COLUMNS = ("text", "label")
RANDOM_STATE = 42
CALIBRATION_METHODS = ("sigmoid", "isotonic")
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = REPOSITORY_ROOT / "dataset" / "sensitivity_dataset.csv"
MODEL_DIR = Path(__file__).resolve().parent / "model"
MODEL_PATH = MODEL_DIR / "sensitivity_model.joblib"
MODEL_HASH_PATH = MODEL_DIR / "sensitivity_model.sha256"
MODEL_META_PATH = MODEL_DIR / "model_meta.json"

_EMAIL_RE = re.compile(
    r"[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9.-]+\.[A-Z]{2,}",
    re.IGNORECASE,
)
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b", re.IGNORECASE)
_SECRET_VALUE = r"[^\s,;.!?]+(?:\s+[^\s,;.!?]+){0,31}"
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)(\b(?:password|passwd|pwd|passphrase|api[_-]?key|"
    r"secret[_-]?token|access[_-]?token|auth[_-]?token|token)\b"
    r"\s*(?:(?:is|was)\s+|[:=]\s*))" + _SECRET_VALUE
)
_ARABIC_PASSWORD_RE = re.compile(
    r"((?:كلمة\s+(?:السر|المرور)|الباسورد|الرقم\s+السري)"
    r"\s*(?:هي|هو|[:=])\s*)" + _SECRET_VALUE
)


def normalize_template(text: str) -> str:
    """Normalize sensitive values and formatting for duplicate-template grouping."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = _EMAIL_RE.sub("<email>", normalized)
    normalized = _AWS_KEY_RE.sub("<api_key>", normalized)
    normalized = _SECRET_ASSIGNMENT_RE.sub(r"\1<secret>", normalized)
    normalized = _ARABIC_PASSWORD_RE.sub(r"\1<secret>", normalized)
    normalized = re.sub(r"\d+", "<number>", normalized)
    normalized = re.sub(r"[^\w<>]+", " ", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load and validate the designated training CSV without type inference."""
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(data.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Expected dataset columns {EXPECTED_COLUMNS}, found {tuple(data.columns)}."
        )
    if data.empty:
        raise ValueError("Training dataset is empty.")
    if data["text"].str.strip().eq("").any():
        raise ValueError("Training dataset contains an empty text value.")
    if data["label"].str.strip().ne(data["label"]).any():
        raise ValueError("Training labels must not contain surrounding whitespace.")
    if set(data["label"]) != set(LABEL_ORDER):
        raise ValueError(
            f"Expected exactly labels {LABEL_ORDER}; found {tuple(sorted(set(data['label'])))}."
        )
    return data.reset_index(drop=True)


def grouped_stratified_split(
    data: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return disjoint stratified 60/20/20 indices and group IDs.

    Group-preserving folds can differ from exact row ratios by one because a
    duplicate-template group cannot be split across partitions.
    """
    labels = data["label"].to_numpy()
    groups = np.asarray([normalize_template(text) for text in data["text"]])
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    folds = [
        test_indices
        for _, test_indices in splitter.split(
            np.zeros(len(data)),
            labels,
            groups,
        )
    ]

    test_indices = np.sort(folds[0])
    validation_indices = np.sort(folds[1])
    train_indices = np.sort(np.concatenate(folds[2:]))
    splits = (train_indices, validation_indices, test_indices)

    index_sets = [set(indices.tolist()) for indices in splits]
    if any(
        index_sets[left].intersection(index_sets[right])
        for left in range(len(index_sets))
        for right in range(left + 1, len(index_sets))
    ):
        raise RuntimeError("Grouped split unexpectedly assigned rows more than once.")

    group_sets = [set(groups[indices]) for indices in splits]
    if any(
        group_sets[left].intersection(group_sets[right])
        for left in range(len(group_sets))
        for right in range(left + 1, len(group_sets))
    ):
        raise RuntimeError("A normalized text template leaked across data splits.")

    expected_sizes = (
        round(len(data) * 0.60),
        round(len(data) * 0.20),
        round(len(data) * 0.20),
    )
    if any(
        abs(len(indices) - expected) > 1
        for indices, expected in zip(splits, expected_sizes)
    ):
        raise RuntimeError("Grouped split did not produce the requested 60/20/20 sizes.")
    return (*splits, groups)


def grouped_cv_splits(
    labels: Sequence[str],
    groups: Sequence[str],
    n_splits: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create group-disjoint stratified folds for classifier calibration."""
    labels_array = np.asarray(labels)
    groups_array = np.asarray(groups)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    folds = list(
        splitter.split(
            np.zeros(len(labels_array)),
            labels_array,
            groups_array,
        )
    )
    for train_indices, calibration_indices in folds:
        if set(groups_array[train_indices]).intersection(
            groups_array[calibration_indices]
        ):
            raise RuntimeError("A normalized template leaked across calibration folds.")
    return folds


def ordered_probabilities(model: object, texts: Sequence[str]) -> np.ndarray:
    """Return predict_proba columns in the stable LOW/MEDIUM/HIGH order."""
    model_classes = list(getattr(model, "classes_"))
    probabilities = np.asarray(getattr(model, "predict_proba")(list(texts)))
    try:
        order = [model_classes.index(label) for label in LABEL_ORDER]
    except ValueError as exc:
        raise ValueError("Trained model does not expose all expected classes.") from exc
    return probabilities[:, order]


def labeled_log_loss(
    labels: Sequence[str],
    probabilities: np.ndarray,
) -> float:
    """Compute log-loss with probability columns in sklearn's label order."""
    column_order = [LABEL_ORDER.index(label) for label in LOG_LOSS_LABEL_ORDER]
    return float(
        log_loss(
            labels,
            probabilities[:, column_order],
            labels=LOG_LOSS_LABEL_ORDER,
        )
    )


def _pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            (
                "classifier",
                LogisticRegression(class_weight="balanced", max_iter=1000),
            ),
        ]
    )


def _calibrated_classifier(
    method: str,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(
        estimator=_pipeline(),
        method=method,  # type: ignore
        cv=cv_splits,
        ensemble=True,
    )


def choose_calibration_method(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    train_groups: Sequence[str],
    validation_texts: Sequence[str],
    validation_labels: Sequence[str],
) -> tuple[str, dict[str, float]]:
    """Select sigmoid or isotonic calibration by validation log-loss."""
    cv_splits = grouped_cv_splits(train_labels, train_groups) # type: ignore
    scores: dict[str, float] = {}
    for method in CALIBRATION_METHODS:
        candidate = _calibrated_classifier(method, cv_splits)
        candidate.fit(list(train_texts), list(train_labels)) # type: ignore
        probabilities = ordered_probabilities(candidate, validation_texts) # type: ignore
        scores[method] = labeled_log_loss(validation_labels, probabilities) # type: ignore

    selected_method = min(CALIBRATION_METHODS, key=scores.__getitem__)
    return selected_method, scores


def train_model(dataset_path: Path | None = None) -> dict[str, object]:
    """Select calibration on validation data and save the final verified model."""
    source_path = Path(dataset_path or DATASET_PATH).resolve()
    try:
        relative_dataset_path = source_path.relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError as exc:
        raise ValueError("The training dataset must be inside the repository.") from exc

    data = load_dataset(source_path)
    train_indices, validation_indices, test_indices, groups = (
        grouped_stratified_split(data)
    )
    texts = data["text"].to_numpy()
    labels = data["label"].to_numpy()

    selected_method, validation_log_loss = choose_calibration_method(
        texts[train_indices], # type: ignore
        labels[train_indices],# type: ignore
        groups[train_indices],# type: ignore
        texts[validation_indices],# type: ignore
        labels[validation_indices],# type: ignore
    )
    train_validation_indices = np.sort(
        np.concatenate((train_indices, validation_indices))
    )
    final_cv = grouped_cv_splits(
        labels[train_validation_indices],# type: ignore
        groups[train_validation_indices],# type: ignore
    )
    final_model = _calibrated_classifier(selected_method, final_cv)
    final_model.fit(
        texts[train_validation_indices].tolist(), # type: ignore
        labels[train_validation_indices].tolist(),# type: ignore
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    model_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    MODEL_HASH_PATH.write_text(f"{model_hash}\n", encoding="ascii")

    metadata: dict[str, object] = {
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "dataset_row_count": len(data),
        "dataset_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "dataset_path": relative_dataset_path,
        "random_state": RANDOM_STATE,
        "split_ratios": {"train": 0.60, "validation": 0.20, "test": 0.20},
        "calibration_method": selected_method,
        "validation_log_loss": validation_log_loss,
        "model_fit_rows": len(train_validation_indices),
        "test_rows": len(test_indices),
    }
    MODEL_META_PATH.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"Dataset: {source_path}")
    print(
        "Grouped split sizes: "
        f"train={len(train_indices)}, validation={len(validation_indices)}, "
        f"test={len(test_indices)}"
    )
    print("Validation log-loss by calibration method:")
    for method in CALIBRATION_METHODS:
        print(f"  {method}: {validation_log_loss[method]:.6f}")
    print(f"Selected calibration method: {selected_method}")
    print(f"Saved final model: {MODEL_PATH}")
    print(f"Saved SHA-256: {MODEL_HASH_PATH}")
    print(f"Saved model metadata: {MODEL_META_PATH}")
    return metadata


def main() -> None:
    train_model()


if __name__ == "__main__":
    main()
