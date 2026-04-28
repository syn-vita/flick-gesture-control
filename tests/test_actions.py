import json
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

sys.modules["pycaw"] = MagicMock()
sys.modules["pycaw.pycaw"] = MagicMock()
sys.modules["comtypes"] = MagicMock()

import config


@contextmanager
def temp_dir():
    path = Path.cwd() / f".test-temp-{uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def make_dispatcher(path, gesture_map=None, runtime_settings=None):
    from actions import ActionDispatcher

    if gesture_map is None:
        gesture_map = config.DEFAULT_GESTURE_MAP
    map_path = path / "gesture_map.json"
    map_path.write_text(json.dumps(gesture_map))
    return ActionDispatcher(map_path=str(map_path), pinch_baseline=0.2, runtime_settings=runtime_settings)


def test_loads_gesture_map():
    with temp_dir() as path:
        dispatcher = make_dispatcher(path)
        assert dispatcher.gesture_map["THUMBS_UP"]["action"] == "type_word"


def test_missing_map_writes_defaults():
    from actions import ActionDispatcher

    with temp_dir() as path:
        map_path = path / "gesture_map.json"
        dispatcher = ActionDispatcher(map_path=str(map_path), pinch_baseline=0.2)
        assert map_path.exists()
        assert dispatcher.gesture_map["THUMBS_UP"]["action"] == "type_word"


def test_malformed_map_falls_back():
    from actions import ActionDispatcher

    with temp_dir() as path:
        map_path = path / "gesture_map.json"
        map_path.write_text("NOT JSON{{{")
        dispatcher = ActionDispatcher(map_path=str(map_path), pinch_baseline=0.2)
        assert dispatcher.gesture_map["THUMBS_UP"]["action"] == "type_word"


def test_cooldown_blocks_repeated_action():
    with temp_dir() as path:
        dispatcher = make_dispatcher(path)
        with patch("pyautogui.typewrite"), patch("pyautogui.press"):
            dispatcher.dispatch("THUMBS_UP", 0.0)
            first_time = dispatcher.last_action_time
            dispatcher.dispatch("THUMBS_UP", 0.0)
            assert dispatcher.last_action_time == first_time


def test_nothing_action_no_op():
    gesture_map = {
        **config.DEFAULT_GESTURE_MAP,
        "OPEN_PALM": {"action": "nothing"},
    }
    with temp_dir() as path:
        dispatcher = make_dispatcher(path, gesture_map)
        dispatcher.dispatch("OPEN_PALM", 0.0)


def test_pinch_no_cooldown():
    gesture_map = {
        **config.DEFAULT_GESTURE_MAP,
        "PINCH": {"action": "nothing"},
    }
    with temp_dir() as path:
        dispatcher = make_dispatcher(path, gesture_map)
        dispatcher.dispatch("PINCH", 0.1)
        dispatcher.dispatch("PINCH", 0.1)


def test_dispatcher_uses_runtime_cooldown_override():
    with temp_dir() as path:
        gesture_map = {"THUMBS_UP": {"action": "type_word", "value": "go"}}
        dispatcher = make_dispatcher(path, gesture_map, runtime_settings={"COOLDOWN_SECONDS": 99})

        with patch("pyautogui.typewrite"), patch("pyautogui.press"):
            dispatcher.dispatch("THUMBS_UP", 0.0)
            first_time = dispatcher.last_action_time
            dispatcher.dispatch("THUMBS_UP", 0.0)
            assert dispatcher.last_action_time == first_time


def test_dispatcher_uses_runtime_type_interval_override():
    with temp_dir() as path:
        gesture_map = {"THUMBS_UP": {"action": "type_word", "value": "go"}}
        dispatcher = make_dispatcher(path, gesture_map, runtime_settings={"TYPEWRITE_INTERVAL_SECONDS": 0.2})

        with patch("pyautogui.typewrite") as typewrite, patch("pyautogui.press"):
            dispatcher.dispatch("THUMBS_UP", 0.0)
            assert typewrite.call_args.kwargs["interval"] == 0.2
