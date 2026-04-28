import json
import logging
import os
import time

import pyautogui

import config

logger = logging.getLogger(__name__)


class ActionDispatcher:
    def __init__(
        self,
        map_path: str = "gesture_map.json",
        pinch_baseline: float = None,
        runtime_settings: dict | None = None,
    ):
        self.map_path = map_path
        self.pinch_baseline = pinch_baseline or config.PINCH_THRESHOLD
        self.runtime_settings = runtime_settings or {}
        self.last_action_time = 0.0
        self.gesture_map = self._load_map()
        self._volume_interface = None
        self._init_audio()

    def _load_map(self) -> dict:
        if not os.path.exists(self.map_path):
            logger.warning("gesture_map.json not found, writing defaults")
            self._write_defaults()
            return dict(config.DEFAULT_GESTURE_MAP)
        try:
            with open(self.map_path, "r", encoding="utf-8") as map_file:
                return json.load(map_file)
        except (json.JSONDecodeError, OSError) as error:
            logger.warning("gesture_map.json malformed (%s), using defaults", error)
            return dict(config.DEFAULT_GESTURE_MAP)

    def _write_defaults(self) -> None:
        try:
            with open(self.map_path, "w", encoding="utf-8") as map_file:
                json.dump(config.DEFAULT_GESTURE_MAP, map_file, indent=config.JSON_INDENT)
        except OSError as error:
            logger.error("Could not write default gesture_map.json: %s", error)

    def _init_audio(self) -> None:
        try:
            from pycaw.pycaw import AudioUtilities
            speakers = AudioUtilities.GetSpeakers()
            self._volume_interface = speakers.EndpointVolume
        except Exception as error:
            logger.warning("pycaw unavailable: %s", error)

    def _setting(self, key: str, default):
        return self.runtime_settings.get(key, default)

    def dispatch(self, gesture: str, pinch_distance: float) -> None:
        entry = self.gesture_map.get(gesture, {"action": "nothing"})
        action = entry.get("action", "nothing")

        if gesture == "PINCH":
            self._dispatch_continuous(action, pinch_distance)
            return

        now = time.time()
        if action != "nothing" and (now - self.last_action_time) < self._setting(
            "COOLDOWN_SECONDS", config.COOLDOWN_SECONDS
        ):
            return

        if self._dispatch_discrete(action, entry):
            self.last_action_time = now

    def _dispatch_discrete(self, action: str, entry: dict) -> bool:
        if action == "nothing":
            return False
        if action == "type_word":
            pyautogui.typewrite(
                entry.get("value", ""),
                interval=self._setting("TYPEWRITE_INTERVAL_SECONDS", config.TYPEWRITE_INTERVAL_SECONDS),
            )
            pyautogui.press("enter")
            return True
        if action == "mute_toggle":
            return self._toggle_mute()
        if action == "media_play_pause":
            pyautogui.press("playpause")
            return True
        if action == "media_next":
            pyautogui.press("nexttrack")
            return True
        logger.warning("Unknown action: %s", action)
        return False

    def _dispatch_continuous(self, action: str, pinch_distance: float) -> None:
        if action == "nothing":
            return
        normalized = self._normalize_pinch(pinch_distance)
        if action == "volume":
            self._set_volume(normalized)
        elif action == "scroll":
            pyautogui.scroll(int((normalized - 0.5) * self._setting("SCROLL_DELTA_SCALE", config.SCROLL_DELTA_SCALE)))
        elif action == "brightness":
            logger.warning("Brightness control not yet implemented")

    def _normalize_pinch(self, distance: float) -> float:
        pinch_threshold = self._setting("PINCH_THRESHOLD", config.PINCH_THRESHOLD)
        ratio = (distance - pinch_threshold) / max(
            self.pinch_baseline - pinch_threshold,
            config.PINCH_NORMALIZE_MIN_DENOMINATOR,
        )
        return max(0.0, min(1.0, ratio))

    def _toggle_mute(self) -> bool:
        if self._volume_interface is None:
            logger.warning("pycaw unavailable, cannot toggle mute")
            return False
        try:
            current = self._volume_interface.GetMute()
            self._volume_interface.SetMute(not current, None)
            return True
        except Exception as error:
            logger.error("Mute toggle failed: %s", error)
            return False

    def _set_volume(self, level: float) -> None:
        if self._volume_interface is None:
            logger.warning("pycaw unavailable, cannot set volume")
            return
        try:
            self._volume_interface.SetMasterVolumeLevelScalar(level, None)
        except Exception as error:
            logger.error("Volume set failed: %s", error)

    def get_volume_percent(self) -> int:
        if self._volume_interface is None:
            return 0
        try:
            return int(self._volume_interface.GetMasterVolumeLevelScalar() * config.PERCENT_SCALE)
        except Exception:
            return 0
