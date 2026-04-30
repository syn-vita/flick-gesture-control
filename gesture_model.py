from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import numpy as np

import config
from gesture_features import FEATURE_VERSION, extract_features


@dataclass
class GestureModel:
    estimator: object
    label_order: list[str]
    confidence_threshold: float

    def predict_features(self, features: np.ndarray) -> tuple[str, float]:
        probabilities = np.asarray(self.estimator.predict_proba([features])[0], dtype=float)
        best_index = int(np.argmax(probabilities))
        confidence = float(probabilities[best_index])
        label = self.label_order[best_index]
        if confidence < self.confidence_threshold:
            return "UNKNOWN", confidence
        return label, confidence

    def predict_gesture(self, landmarks) -> tuple[str, float]:
        return self.predict_features(extract_features(landmarks))


def _package_version(distribution_name: str) -> str | None:
    try:
        return version(distribution_name)
    except PackageNotFoundError:
        return None


def _validate_metadata_package_version(metadata: dict, key: str, distribution_name: str) -> None:
    expected = metadata.get(key)
    if expected is None:
        return

    installed = _package_version(distribution_name)
    if installed != expected:
        raise ValueError(f"{key} mismatch: artifact expects {expected}, installed {installed}")


def _validate_label_order(label_order, estimator) -> list[str]:
    if not isinstance(label_order, list):
        raise ValueError("Gesture model metadata must define label_order as a list")

    if len(label_order) != len(config.GESTURE_LABELS) or len(set(label_order)) != len(label_order):
        raise ValueError("Gesture model metadata must define a complete unique ordering of config.GESTURE_LABELS")

    invalid = [label for label in label_order if label not in config.GESTURE_LABELS]
    if invalid or set(label_order) != set(config.GESTURE_LABELS):
        raise ValueError("Gesture model metadata must define a complete unique ordering of config.GESTURE_LABELS")

    if not hasattr(estimator, "classes_"):
        raise ValueError("Gesture estimator must expose classes_ to validate predict_proba output order")

    estimator_classes = [str(label) for label in estimator.classes_]
    if estimator_classes != label_order:
        raise ValueError("Gesture model metadata label_order does not match estimator.classes_")

    return label_order


def _validate_estimator(estimator) -> None:
    if not hasattr(estimator, "predict_proba"):
        raise ValueError("Gesture estimator must expose predict_proba")


def load_gesture_model(
    model_path: Path | str = config.GESTURE_MODEL_PATH,
    meta_path: Path | str = config.GESTURE_MODEL_META_PATH,
) -> GestureModel:
    model_file = Path(model_path)
    meta_file = Path(meta_path)
    if not model_file.exists() or not meta_file.exists():
        raise FileNotFoundError("Gesture model artifacts are missing")

    estimator = joblib.load(model_file)
    _validate_estimator(estimator)
    metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    feature_version = metadata["feature_version"]
    if feature_version != FEATURE_VERSION or feature_version != config.GESTURE_FEATURE_VERSION:
        raise ValueError("Feature version mismatch")
    _validate_metadata_package_version(metadata, "joblib_version", "joblib")
    _validate_metadata_package_version(metadata, "sklearn_version", "scikit-learn")

    return GestureModel(
        estimator=estimator,
        label_order=_validate_label_order(metadata["label_order"], estimator),
        confidence_threshold=float(
            metadata.get("confidence_threshold", config.GESTURE_MODEL_CONFIDENCE_THRESHOLD)
        ),
    )
