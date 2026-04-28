import shutil
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def make_landmark(x, y, z=0.0):
    point = MagicMock()
    point.x = x
    point.y = y
    point.z = z
    return point


def make_temp_dir() -> Path:
    path = Path(f"tmp_gesture_dataset_{uuid.uuid4().hex}")
    path.mkdir()
    return path


def test_write_and_load_labeled_samples_round_trip():
    from gesture_dataset import load_labeled_samples, write_labeled_sample

    temp_dir = make_temp_dir()
    try:
        output_path = temp_dir / "samples.jsonl"
        sample_landmarks = [
            make_landmark(0.10 + (index * 0.01), 0.90 - (index * 0.02), z=index * 0.005) for index in range(21)
        ]

        write_labeled_sample(output_path, "OPEN_PALM", sample_landmarks, source="local")
        loaded = load_labeled_samples([output_path])

        assert len(loaded) == 1
        assert loaded[0]["label"] == "OPEN_PALM"
        assert loaded[0]["source"] == "local"
        assert len(loaded[0]["landmarks"]) == 21
        assert loaded[0]["landmarks"][0] == {"x": sample_landmarks[0].x, "y": sample_landmarks[0].y, "z": sample_landmarks[0].z}
        assert loaded[0]["landmarks"][7] == {"x": sample_landmarks[7].x, "y": sample_landmarks[7].y, "z": sample_landmarks[7].z}
        assert loaded[0]["landmarks"][-1] == {
            "x": sample_landmarks[-1].x,
            "y": sample_landmarks[-1].y,
            "z": sample_landmarks[-1].z,
        }
    finally:
        shutil.rmtree(temp_dir)


def test_normalize_label_maps_public_aliases():
    from gesture_dataset import normalize_label

    assert normalize_label("PALM") == "OPEN_PALM"
    assert normalize_label("FIST") == "CLOSED_FIST"
    assert normalize_label("THUMB_UP") == "THUMBS_UP"
    assert normalize_label("NO_GESTURE") == "UNKNOWN"
    assert normalize_label("palm") == "OPEN_PALM"
    assert normalize_label("thumb_up") == "THUMBS_UP"


def test_load_labeled_samples_raises_for_missing_path():
    from gesture_dataset import load_labeled_samples

    missing_path = Path("tmp_gesture_dataset_missing.jsonl")

    with pytest.raises(FileNotFoundError, match=str(missing_path)):
        load_labeled_samples([missing_path])
