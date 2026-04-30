import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import pytest


class FakeEstimator:
    classes_ = np.array(["OPEN_PALM", "CLOSED_FIST", "THUMBS_UP", "PINCH", "UNKNOWN"])

    def predict_proba(self, rows):
        return np.array([[0.05, 0.10, 0.80, 0.03, 0.02]])


class EstimatorWithoutPredictProba:
    classes_ = np.array(["OPEN_PALM", "CLOSED_FIST", "THUMBS_UP", "PINCH", "UNKNOWN"])


class EstimatorWithoutClasses:
    def predict_proba(self, rows):
        return np.array([[0.05, 0.10, 0.80, 0.03, 0.02]])


def write_artifacts(model_path, meta_path, metadata, estimator=None):
    joblib.dump(estimator or FakeEstimator(), model_path)
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")


@contextmanager
def artifact_paths():
    try:
        with tempfile.TemporaryDirectory(dir=".") as temp_dir:
            probe_path = Path(temp_dir) / ".probe"
            probe_path.write_text("ok", encoding="utf-8")
            probe_path.unlink()
            yield Path(temp_dir) / "gesture_model.pkl", Path(temp_dir) / "gesture_model_meta.json"
            return
    except PermissionError:
        with tempfile.NamedTemporaryFile(dir="models", prefix="gesture-model-", suffix=".pkl", delete=False) as model_file:
            model_path = Path(model_file.name)
        try:
            with tempfile.NamedTemporaryFile(dir="models", prefix="gesture-model-", suffix=".json", delete=False) as meta_file:
                meta_path = Path(meta_file.name)
            try:
                yield model_path, meta_path
            finally:
                if meta_path.exists():
                    meta_path.unlink()
        finally:
            if model_path.exists():
                model_path.unlink()


def test_load_model_raises_for_missing_artifact():
    from gesture_model import load_gesture_model

    with pytest.raises(FileNotFoundError):
        load_gesture_model(Path("models/missing.pkl"), Path("models/missing.json"))


def test_predict_gesture_returns_unknown_below_threshold():
    from gesture_model import load_gesture_model

    with artifact_paths() as (model_path, meta_path):
        write_artifacts(
            model_path,
            meta_path,
            {
                "label_order": ["OPEN_PALM", "CLOSED_FIST", "THUMBS_UP", "PINCH", "UNKNOWN"],
                "confidence_threshold": 0.95,
                "feature_version": 1,
            },
        )

        model = load_gesture_model(model_path, meta_path)
        label, confidence = model.predict_features(np.zeros(74, dtype=float))

        assert label == "UNKNOWN"
        assert confidence == 0.80


def test_load_model_raises_for_feature_version_mismatch():
    from gesture_model import load_gesture_model

    with artifact_paths() as (model_path, meta_path):
        write_artifacts(
            model_path,
            meta_path,
            {
                "label_order": ["OPEN_PALM", "CLOSED_FIST", "THUMBS_UP", "PINCH", "UNKNOWN"],
                "confidence_threshold": 0.70,
                "feature_version": 999,
            },
        )

        with pytest.raises(ValueError, match="Feature version mismatch"):
            load_gesture_model(model_path, meta_path)


def test_load_model_raises_for_label_order_model_output_mismatch():
    from gesture_model import load_gesture_model

    with artifact_paths() as (model_path, meta_path):
        write_artifacts(
            model_path,
            meta_path,
            {
                "label_order": ["THUMBS_UP", "CLOSED_FIST", "OPEN_PALM", "PINCH", "UNKNOWN"],
                "confidence_threshold": 0.70,
                "feature_version": 1,
            },
        )

        with pytest.raises(ValueError, match="label_order does not match estimator.classes_"):
            load_gesture_model(model_path, meta_path)


def test_load_model_raises_for_incomplete_label_order():
    from gesture_model import load_gesture_model

    with artifact_paths() as (model_path, meta_path):
        write_artifacts(
            model_path,
            meta_path,
            {
                "label_order": ["OPEN_PALM", "CLOSED_FIST", "THUMBS_UP", "PINCH"],
                "confidence_threshold": 0.70,
                "feature_version": 1,
            },
        )

        with pytest.raises(ValueError, match="complete unique ordering"):
            load_gesture_model(model_path, meta_path)


def test_load_model_raises_for_duplicate_label_order():
    from gesture_model import load_gesture_model

    with artifact_paths() as (model_path, meta_path):
        write_artifacts(
            model_path,
            meta_path,
            {
                "label_order": ["OPEN_PALM", "CLOSED_FIST", "THUMBS_UP", "PINCH", "PINCH"],
                "confidence_threshold": 0.70,
                "feature_version": 1,
            },
        )

        with pytest.raises(ValueError, match="complete unique ordering"):
            load_gesture_model(model_path, meta_path)


def test_load_model_raises_for_joblib_version_mismatch():
    from gesture_model import load_gesture_model

    with artifact_paths() as (model_path, meta_path):
        write_artifacts(
            model_path,
            meta_path,
            {
                "label_order": ["OPEN_PALM", "CLOSED_FIST", "THUMBS_UP", "PINCH", "UNKNOWN"],
                "confidence_threshold": 0.70,
                "feature_version": 1,
                "joblib_version": "__joblib_version_mismatch__",
            },
        )

        with pytest.raises(ValueError, match="joblib_version mismatch"):
            load_gesture_model(model_path, meta_path)


def test_load_model_raises_for_sklearn_version_mismatch():
    from gesture_model import load_gesture_model

    with artifact_paths() as (model_path, meta_path):
        write_artifacts(
            model_path,
            meta_path,
            {
                "label_order": ["OPEN_PALM", "CLOSED_FIST", "THUMBS_UP", "PINCH", "UNKNOWN"],
                "confidence_threshold": 0.70,
                "feature_version": 1,
                "sklearn_version": "__sklearn_version_mismatch__",
            },
        )

        with pytest.raises(ValueError, match="sklearn_version mismatch"):
            load_gesture_model(model_path, meta_path)


def test_load_model_raises_when_estimator_lacks_predict_proba():
    from gesture_model import load_gesture_model

    with artifact_paths() as (model_path, meta_path):
        write_artifacts(
            model_path,
            meta_path,
            {
                "label_order": ["OPEN_PALM", "CLOSED_FIST", "THUMBS_UP", "PINCH", "UNKNOWN"],
                "confidence_threshold": 0.70,
                "feature_version": 1,
            },
            estimator=EstimatorWithoutPredictProba(),
        )

        with pytest.raises(ValueError, match="must expose predict_proba"):
            load_gesture_model(model_path, meta_path)


def test_load_model_raises_when_estimator_lacks_classes():
    from gesture_model import load_gesture_model

    with artifact_paths() as (model_path, meta_path):
        write_artifacts(
            model_path,
            meta_path,
            {
                "label_order": ["OPEN_PALM", "CLOSED_FIST", "THUMBS_UP", "PINCH", "UNKNOWN"],
                "confidence_threshold": 0.70,
                "feature_version": 1,
            },
            estimator=EstimatorWithoutClasses(),
        )

        with pytest.raises(ValueError, match="must expose classes_"):
            load_gesture_model(model_path, meta_path)
