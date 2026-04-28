import json
import shutil
from uuid import uuid4
from contextlib import contextmanager
from pathlib import Path

import config


@contextmanager
def temp_dir():
    path = Path.cwd() / f".test-temp-{uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_load_settings_returns_defaults_when_file_missing():
    from settings_store import load_app_settings

    with temp_dir() as path:
        settings_path = path / "app_settings.json"
        loaded = load_app_settings(settings_path)

        assert loaded["STABILITY_FRAMES"] == config.STABILITY_FRAMES
        assert loaded["CAMERA_WIDTH"] == config.CAMERA_WIDTH


def test_load_settings_merges_overrides():
    from settings_store import load_app_settings

    with temp_dir() as path:
        settings_path = path / "app_settings.json"
        settings_path.write_text(
            json.dumps(
                {
                    "STABILITY_FRAMES": 12,
                    "COOLDOWN_SECONDS": 0.75,
                }
            ),
            encoding="utf-8",
        )

        loaded = load_app_settings(settings_path)

        assert loaded["STABILITY_FRAMES"] == 12
        assert loaded["COOLDOWN_SECONDS"] == 0.75
        assert loaded["PINCH_THRESHOLD"] == config.PINCH_THRESHOLD


def test_load_settings_falls_back_when_file_malformed():
    from settings_store import load_app_settings

    with temp_dir() as path:
        settings_path = path / "app_settings.json"
        settings_path.write_text("{bad json", encoding="utf-8")

        loaded = load_app_settings(settings_path)

        assert loaded["PINCH_SMOOTHING_WINDOW"] == config.PINCH_SMOOTHING_WINDOW


def test_save_settings_writes_flat_json():
    from settings_store import save_app_settings

    with temp_dir() as path:
        settings_path = path / "app_settings.json"
        payload = {
            "STABILITY_FRAMES": 20,
            "PINCH_THRESHOLD": 0.09,
            "PINCH_SMOOTHING_WINDOW": 5,
            "OPEN_PALM_MIN_FINGERS": 3,
            "THUMB_WRIST_MARGIN": 0.05,
            "SHOW_CALIBRATION_EVERY_TIME": False,
            "CAMERA_INDEX": 1,
            "CAMERA_WIDTH": 1920,
            "CAMERA_HEIGHT": 1080,
            "COOLDOWN_SECONDS": 1.25,
            "TYPEWRITE_INTERVAL_SECONDS": 0.02,
            "SCROLL_DELTA_SCALE": 30,
            "RESTART_DEBOUNCE_SECONDS": 2.0,
        }

        save_app_settings(settings_path, payload)
        written = json.loads(settings_path.read_text(encoding="utf-8"))

        assert written == payload


def test_settings_keys_match_supported_defaults():
    expected_keys = {
        "STABILITY_FRAMES",
        "PINCH_THRESHOLD",
        "PINCH_SMOOTHING_WINDOW",
        "OPEN_PALM_MIN_FINGERS",
        "THUMB_WRIST_MARGIN",
        "SHOW_CALIBRATION_EVERY_TIME",
        "CAMERA_INDEX",
        "CAMERA_WIDTH",
        "CAMERA_HEIGHT",
        "COOLDOWN_SECONDS",
        "TYPEWRITE_INTERVAL_SECONDS",
        "SCROLL_DELTA_SCALE",
        "RESTART_DEBOUNCE_SECONDS",
    }

    assert set(config.DEFAULT_APP_SETTINGS) == expected_keys


def test_restart_required_when_detector_setting_changes():
    from settings_store import restart_required

    before = {
        "STABILITY_FRAMES": 25,
        "PINCH_THRESHOLD": 0.10,
    }
    after = {
        "STABILITY_FRAMES": 30,
        "PINCH_THRESHOLD": 0.10,
    }

    assert restart_required(before, after) is True


def test_restart_required_when_mapping_changes():
    from settings_store import gesture_map_changed

    before = {
        "THUMBS_UP": {"action": "type_word", "value": "proceed"},
        "PINCH": {"action": "volume"},
    }
    after = {
        "THUMBS_UP": {"action": "mute_toggle"},
        "PINCH": {"action": "volume"},
    }

    assert gesture_map_changed(before, after) is True


def test_restart_not_required_when_values_match():
    from settings_store import restart_required

    before = {
        "STABILITY_FRAMES": 25,
        "PINCH_THRESHOLD": 0.10,
    }
    after = dict(before)

    assert restart_required(before, after) is False


def test_load_gesture_map_falls_back_when_file_malformed():
    from settings_store import load_gesture_map

    with temp_dir() as path:
        gesture_map_path = path / "gesture_map.json"
        gesture_map_path.write_text("{oops", encoding="utf-8")

        loaded = load_gesture_map(gesture_map_path)

        assert loaded["PINCH"]["action"] == config.DEFAULT_GESTURE_MAP["PINCH"]["action"]
