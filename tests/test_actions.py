import json
import sys
from unittest.mock import MagicMock, patch

sys.modules["pycaw"] = MagicMock()
sys.modules["pycaw.pycaw"] = MagicMock()
sys.modules["comtypes"] = MagicMock()

import config


def make_dispatcher(tmp_path, gesture_map=None):
    from actions import ActionDispatcher

    if gesture_map is None:
        gesture_map = config.DEFAULT_GESTURE_MAP
    map_path = tmp_path / "gesture_map.json"
    map_path.write_text(json.dumps(gesture_map))
    return ActionDispatcher(map_path=str(map_path), pinch_baseline=0.2)


def test_loads_gesture_map(tmp_path):
    dispatcher = make_dispatcher(tmp_path)
    assert dispatcher.gesture_map["THUMBS_UP"]["action"] == "type_word"


def test_missing_map_writes_defaults(tmp_path):
    from actions import ActionDispatcher

    map_path = tmp_path / "gesture_map.json"
    dispatcher = ActionDispatcher(map_path=str(map_path), pinch_baseline=0.2)
    assert map_path.exists()
    assert dispatcher.gesture_map["THUMBS_UP"]["action"] == "type_word"


def test_malformed_map_falls_back(tmp_path):
    from actions import ActionDispatcher

    map_path = tmp_path / "gesture_map.json"
    map_path.write_text("NOT JSON{{{")
    dispatcher = ActionDispatcher(map_path=str(map_path), pinch_baseline=0.2)
    assert dispatcher.gesture_map["THUMBS_UP"]["action"] == "type_word"


def test_cooldown_blocks_repeated_action(tmp_path):
    dispatcher = make_dispatcher(tmp_path)
    with patch("pyautogui.typewrite"), patch("pyautogui.press"):
        dispatcher.dispatch("THUMBS_UP", 0.0)
        first_time = dispatcher.last_action_time
        dispatcher.dispatch("THUMBS_UP", 0.0)
        assert dispatcher.last_action_time == first_time


def test_nothing_action_no_op(tmp_path):
    gesture_map = {
        **config.DEFAULT_GESTURE_MAP,
        "OPEN_PALM": {"action": "nothing"},
    }
    dispatcher = make_dispatcher(tmp_path, gesture_map)
    dispatcher.dispatch("OPEN_PALM", 0.0)


def test_pinch_no_cooldown(tmp_path):
    gesture_map = {
        **config.DEFAULT_GESTURE_MAP,
        "PINCH": {"action": "nothing"},
    }
    dispatcher = make_dispatcher(tmp_path, gesture_map)
    dispatcher.dispatch("PINCH", 0.1)
    dispatcher.dispatch("PINCH", 0.1)
