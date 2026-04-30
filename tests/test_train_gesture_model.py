import json
import shutil
import uuid
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import joblib
import pytest
from sklearn.ensemble import RandomForestClassifier

import config
from gesture_features import FEATURE_VERSION


def make_temp_dir() -> Path:
    path = Path(f"tmp_train_gesture_model_{uuid.uuid4().hex}")
    path.mkdir()
    return path


def make_sample(label: str) -> dict[str, object]:
    base_points = [
        (0.50, 0.92),
        (0.45, 0.84),
        (0.40, 0.76),
        (0.36, 0.68),
        (0.32, 0.60),
        (0.58, 0.70),
        (0.61, 0.56),
        (0.64, 0.42),
        (0.67, 0.28),
        (0.51, 0.68),
        (0.51, 0.52),
        (0.51, 0.36),
        (0.51, 0.22),
        (0.44, 0.71),
        (0.41, 0.58),
        (0.38, 0.46),
        (0.35, 0.34),
        (0.38, 0.76),
        (0.35, 0.66),
        (0.32, 0.56),
        (0.29, 0.46),
    ]

    adjustments = {
        "OPEN_PALM": {},
        "CLOSED_FIST": {
            4: (0.10, 0.16),
            8: (-0.08, 0.24),
            12: (0.00, 0.22),
            16: (0.06, 0.18),
            20: (0.10, 0.12),
        },
        "THUMBS_UP": {
            4: (-0.06, -0.10),
            8: (-0.02, 0.20),
            12: (0.00, 0.22),
            16: (0.04, 0.20),
            20: (0.08, 0.16),
        },
        "PINCH": {
            4: (0.22, -0.08),
            8: (-0.12, 0.26),
            12: (0.00, 0.04),
            16: (0.02, 0.02),
            20: (0.04, 0.00),
        },
        "UNKNOWN": {
            2: (0.04, -0.02),
            4: (0.12, 0.05),
            8: (-0.02, 0.10),
            12: (0.06, -0.04),
            16: (-0.01, 0.08),
            20: (0.03, -0.02),
        },
    }[label]

    landmarks = []
    for index, (x, y) in enumerate(base_points):
        delta_x, delta_y = adjustments.get(index, (0.0, 0.0))
        landmarks.append({"x": x + delta_x, "y": y + delta_y, "z": index * 0.001})

    return {"label": label, "landmarks": landmarks}


def jitter_sample(sample: dict[str, object], scale: float) -> dict[str, object]:
    landmarks = []
    for index, point in enumerate(sample["landmarks"]):
        landmarks.append(
            {
                "x": point["x"] + ((index % 3) - 1) * scale,
                "y": point["y"] + (((index + 1) % 3) - 1) * scale,
                "z": point["z"],
            }
        )

    return {"label": sample["label"], "landmarks": landmarks}


def to_runtime_landmarks(sample: dict[str, object]):
    return [SimpleNamespace(**point) for point in sample["landmarks"]]


def test_train_and_save_artifacts_creates_model_and_metadata():
    from train_gesture_model import save_artifacts, train_classifier

    samples = [
        make_sample("OPEN_PALM"),
        make_sample("CLOSED_FIST"),
        make_sample("THUMBS_UP"),
        make_sample("PINCH"),
        make_sample("UNKNOWN"),
    ]

    temp_dir = make_temp_dir()
    try:
        model_path = temp_dir / "gesture_model.pkl"
        meta_path = temp_dir / "gesture_model_meta.json"

        estimator, labels = train_classifier(samples)
        save_artifacts(estimator, labels, model_path, meta_path)

        assert model_path.exists()
        assert meta_path.exists()

        loaded_estimator = joblib.load(model_path)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

        assert isinstance(loaded_estimator, RandomForestClassifier)
        assert metadata["model_type"] == "RandomForestClassifier"
        assert metadata["label_order"] == labels
        assert metadata["feature_version"] == FEATURE_VERSION
        assert metadata["confidence_threshold"] == config.GESTURE_MODEL_CONFIDENCE_THRESHOLD
        assert metadata["joblib_version"] == version("joblib")
        assert metadata["sklearn_version"] == version("scikit-learn")
        assert labels == list(loaded_estimator.classes_)

        from gesture_model import load_gesture_model

        model = load_gesture_model(model_path, meta_path)
        assert model.label_order == labels
        assert model.confidence_threshold == config.GESTURE_MODEL_CONFIDENCE_THRESHOLD
    finally:
        shutil.rmtree(temp_dir)


def test_train_save_load_and_predict_round_trip_with_real_landmarks():
    from gesture_model import load_gesture_model
    from train_gesture_model import save_artifacts, train_classifier

    samples = []
    for label in config.GESTURE_LABELS:
        base_sample = make_sample(label)
        samples.extend(
            [
                base_sample,
                jitter_sample(base_sample, 0.003),
                jitter_sample(base_sample, -0.003),
                jitter_sample(base_sample, 0.006),
            ]
        )

    temp_dir = make_temp_dir()
    try:
        model_path = temp_dir / "gesture_model.pkl"
        meta_path = temp_dir / "gesture_model_meta.json"
        runtime_sample = jitter_sample(make_sample("THUMBS_UP"), 0.009)

        estimator, labels = train_classifier(samples)
        save_artifacts(estimator, labels, model_path, meta_path)

        model = load_gesture_model(model_path, meta_path)
        predicted_label, confidence = model.predict_gesture(to_runtime_landmarks(runtime_sample))

        assert predicted_label == "THUMBS_UP"
        assert predicted_label in config.GESTURE_LABELS
        assert config.GESTURE_MODEL_CONFIDENCE_THRESHOLD <= confidence <= 1.0
    finally:
        shutil.rmtree(temp_dir)


def test_train_classifier_raises_for_partial_label_set():
    from train_gesture_model import train_classifier

    samples = [
        make_sample("OPEN_PALM"),
        make_sample("CLOSED_FIST"),
        make_sample("THUMBS_UP"),
    ]

    with pytest.raises(ValueError, match="complete set of gesture labels"):
        train_classifier(samples)
