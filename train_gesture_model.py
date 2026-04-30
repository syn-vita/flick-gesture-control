from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

import config
from gesture_dataset import load_labeled_samples
from gesture_features import FEATURE_VERSION, extract_features


def _sample_to_landmarks(sample: dict):
    return [SimpleNamespace(**point) for point in sample["landmarks"]]


def _validate_training_labels(samples: list[dict]) -> None:
    sample_labels = {str(sample["label"]) for sample in samples}
    expected_labels = set(config.GESTURE_LABELS)

    if sample_labels != expected_labels:
        missing = sorted(expected_labels - sample_labels)
        extra = sorted(sample_labels - expected_labels)
        details = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"unexpected={extra}")
        raise ValueError("Training data must include a complete set of gesture labels: " + ", ".join(details))


def train_classifier(samples: list[dict]):
    if not samples:
        raise ValueError("train_classifier requires at least one sample")

    _validate_training_labels(samples)

    rows = np.array([extract_features(_sample_to_landmarks(sample)) for sample in samples], dtype=float)
    targets = np.array([sample["label"] for sample in samples], dtype=str)

    estimator = RandomForestClassifier(n_estimators=100, random_state=42)
    estimator.fit(rows, targets)

    return estimator, [str(label) for label in estimator.classes_]


def save_artifacts(estimator, labels: list[str], model_path: Path, meta_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(estimator, model_path)
    meta_path.write_text(
        json.dumps(
            {
                "model_type": type(estimator).__name__,
                "label_order": labels,
                "feature_version": FEATURE_VERSION,
                "confidence_threshold": config.GESTURE_MODEL_CONFIDENCE_THRESHOLD,
                "joblib_version": version("joblib"),
                "sklearn_version": version("scikit-learn"),
            },
            indent=config.JSON_INDENT,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--model-out", default=config.GESTURE_MODEL_PATH)
    parser.add_argument("--meta-out", default=config.GESTURE_MODEL_META_PATH)
    args = parser.parse_args()

    samples = load_labeled_samples([Path(path) for path in args.input])
    estimator, labels = train_classifier(samples)
    save_artifacts(estimator, labels, Path(args.model_out), Path(args.meta_out))


if __name__ == "__main__":
    main()
