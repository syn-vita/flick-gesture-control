import shutil
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import config


@contextmanager
def temp_dir():
    path = Path.cwd() / f".test-temp-{uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def make_valid_settings():
    return {
        "STABILITY_FRAMES": 25,
        "PINCH_THRESHOLD": 0.10,
        "PINCH_SMOOTHING_WINDOW": 5,
        "OPEN_PALM_MIN_FINGERS": 3,
        "THUMB_WRIST_MARGIN": 0.05,
        "SHOW_CALIBRATION_EVERY_TIME": False,
        "CAMERA_INDEX": 0,
        "CAMERA_WIDTH": 1280,
        "CAMERA_HEIGHT": 720,
        "COOLDOWN_SECONDS": 1.5,
        "TYPEWRITE_INTERVAL_SECONDS": 0.05,
        "SCROLL_DELTA_SCALE": 20,
        "RESTART_DEBOUNCE_SECONDS": 1.5,
    }


def make_valid_gesture_map():
    return {
        "THUMBS_UP": {"action": "type_word", "value": "proceed"},
        "CLOSED_FIST": {"action": "mute_toggle"},
        "OPEN_PALM": {"action": "nothing"},
        "PINCH": {"action": "volume"},
        "UNKNOWN": {"action": "nothing"},
    }


def test_validate_settings_accepts_valid_payload():
    from settings_validation import validate_app_settings

    errors = validate_app_settings(make_valid_settings())
    assert errors == {}


def test_validate_settings_rejects_invalid_numbers():
    from settings_validation import validate_app_settings

    payload = make_valid_settings()
    payload["STABILITY_FRAMES"] = 0
    payload["CAMERA_WIDTH"] = -1
    payload["PINCH_THRESHOLD"] = 0

    errors = validate_app_settings(payload)

    assert errors["STABILITY_FRAMES"] == "Must be at least 1."
    assert errors["CAMERA_WIDTH"] == "Must be a positive integer."
    assert errors["PINCH_THRESHOLD"] == "Must be greater than 0."


def test_validate_gesture_map_requires_type_word_value():
    from settings_validation import validate_gesture_map

    gesture_map = make_valid_gesture_map()
    gesture_map["THUMBS_UP"] = {"action": "type_word", "value": ""}

    errors = validate_gesture_map(gesture_map)

    assert errors["THUMBS_UP"] == "type_word requires a non-empty value."


def test_validate_gesture_map_rejects_invalid_action_for_pinch():
    from settings_validation import validate_gesture_map

    gesture_map = make_valid_gesture_map()
    gesture_map["PINCH"] = {"action": "mute_toggle"}

    errors = validate_gesture_map(gesture_map)

    assert errors["PINCH"] == "Action is not allowed for this gesture."


def test_save_gesture_map_writes_supported_shape():
    from settings_store import load_gesture_map, save_gesture_map

    gesture_map = make_valid_gesture_map()

    with temp_dir() as path:
        map_path = path / "gesture_map.json"

        save_gesture_map(map_path, gesture_map)
        loaded = load_gesture_map(map_path)

        assert loaded == gesture_map


def test_load_gesture_map_uses_defaults_for_missing_file():
    from settings_store import load_gesture_map

    with temp_dir() as path:
        loaded = load_gesture_map(path / "gesture_map.json")

        assert loaded == config.DEFAULT_GESTURE_MAP


def test_normalize_form_values_converts_strings_to_python_types():
    from settings_ui import normalize_form_values

    raw_settings = {
        "STABILITY_FRAMES": "25",
        "PINCH_THRESHOLD": "0.1",
        "PINCH_SMOOTHING_WINDOW": "5",
        "OPEN_PALM_MIN_FINGERS": "3",
        "THUMB_WRIST_MARGIN": "0.05",
        "SHOW_CALIBRATION_EVERY_TIME": True,
        "CAMERA_INDEX": "0",
        "CAMERA_WIDTH": "1280",
        "CAMERA_HEIGHT": "720",
        "COOLDOWN_SECONDS": "1.5",
        "TYPEWRITE_INTERVAL_SECONDS": "0.05",
        "SCROLL_DELTA_SCALE": "20",
        "RESTART_DEBOUNCE_SECONDS": "1.5",
    }

    normalized = normalize_form_values(raw_settings)

    assert normalized["STABILITY_FRAMES"] == 25
    assert normalized["PINCH_THRESHOLD"] == 0.1
    assert normalized["CAMERA_WIDTH"] == 1280


def test_sanitize_gesture_map_strips_unused_values():
    from settings_ui import sanitize_gesture_map

    gesture_map = {
        "THUMBS_UP": {"action": "mute_toggle", "value": "stale"},
        "PINCH": {"action": "volume", "value": "ignored"},
    }

    sanitized = sanitize_gesture_map(gesture_map)

    assert sanitized["THUMBS_UP"] == {"action": "mute_toggle"}
    assert sanitized["PINCH"] == {"action": "volume"}
