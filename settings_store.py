import json
import logging
from pathlib import Path

import config

logger = logging.getLogger(__name__)


def _coerce_path(path_like) -> Path:
    return path_like if isinstance(path_like, Path) else Path(path_like)


def load_app_settings(path_like="app_settings.json") -> dict:
    path = _coerce_path(path_like)
    merged = dict(config.DEFAULT_APP_SETTINGS)
    if not path.exists():
        return merged
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        logger.warning("app_settings.json malformed or unreadable (%s), using defaults", error)
        return merged
    if not isinstance(raw, dict):
        logger.warning("app_settings.json root must be an object, using defaults")
        return merged
    for key in config.DEFAULT_APP_SETTINGS:
        if key in raw:
            merged[key] = raw[key]
    return merged


def save_app_settings(path_like="app_settings.json", settings=None) -> None:
    path = _coerce_path(path_like)
    payload = settings or {}
    path.write_text(json.dumps(payload, indent=config.JSON_INDENT), encoding="utf-8")


def load_gesture_map(path_like="gesture_map.json") -> dict:
    path = _coerce_path(path_like)
    if not path.exists():
        return dict(config.DEFAULT_GESTURE_MAP)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        logger.warning("gesture_map.json malformed or unreadable (%s), using defaults", error)
        return dict(config.DEFAULT_GESTURE_MAP)
    if not isinstance(raw, dict):
        logger.warning("gesture_map.json root must be an object, using defaults")
        return dict(config.DEFAULT_GESTURE_MAP)
    merged = dict(config.DEFAULT_GESTURE_MAP)
    for gesture, entry in raw.items():
        if isinstance(entry, dict):
            merged[gesture] = dict(entry)
    return merged


def save_gesture_map(path_like="gesture_map.json", gesture_map=None) -> None:
    path = _coerce_path(path_like)
    payload = gesture_map or {}
    path.write_text(json.dumps(payload, indent=config.JSON_INDENT), encoding="utf-8")


RESTART_SENSITIVE_KEYS = tuple(config.DEFAULT_APP_SETTINGS.keys())


def restart_required(before: dict, after: dict) -> bool:
    return any(before.get(key) != after.get(key) for key in RESTART_SENSITIVE_KEYS)


def gesture_map_changed(before: dict, after: dict) -> bool:
    return before != after
