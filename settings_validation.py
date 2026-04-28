import config


DISCRETE_GESTURES = {"THUMBS_UP", "CLOSED_FIST", "OPEN_PALM", "UNKNOWN"}
CONTINUOUS_GESTURES = {"PINCH"}


def validate_app_settings(settings: dict) -> dict:
    errors = {}
    if settings["STABILITY_FRAMES"] < 1:
        errors["STABILITY_FRAMES"] = "Must be at least 1."
    if settings["PINCH_SMOOTHING_WINDOW"] < 1:
        errors["PINCH_SMOOTHING_WINDOW"] = "Must be at least 1."
    if settings["OPEN_PALM_MIN_FINGERS"] not in {1, 2, 3, 4}:
        errors["OPEN_PALM_MIN_FINGERS"] = "Must be between 1 and 4."
    if settings["PINCH_THRESHOLD"] <= 0:
        errors["PINCH_THRESHOLD"] = "Must be greater than 0."
    if settings["THUMB_WRIST_MARGIN"] < 0:
        errors["THUMB_WRIST_MARGIN"] = "Must be at least 0."
    if settings["CAMERA_INDEX"] < 0:
        errors["CAMERA_INDEX"] = "Must be at least 0."
    if settings["CAMERA_WIDTH"] <= 0:
        errors["CAMERA_WIDTH"] = "Must be a positive integer."
    if settings["CAMERA_HEIGHT"] <= 0:
        errors["CAMERA_HEIGHT"] = "Must be a positive integer."
    if settings["COOLDOWN_SECONDS"] < 0:
        errors["COOLDOWN_SECONDS"] = "Must be at least 0."
    if settings["TYPEWRITE_INTERVAL_SECONDS"] < 0:
        errors["TYPEWRITE_INTERVAL_SECONDS"] = "Must be at least 0."
    if settings["SCROLL_DELTA_SCALE"] <= 0:
        errors["SCROLL_DELTA_SCALE"] = "Must be a positive integer."
    if settings["RESTART_DEBOUNCE_SECONDS"] < 0:
        errors["RESTART_DEBOUNCE_SECONDS"] = "Must be at least 0."
    return errors


def validate_gesture_map(gesture_map: dict) -> dict:
    errors = {}
    for gesture, entry in gesture_map.items():
        action = entry.get("action", "nothing")
        allowed = config.CONTINUOUS_ACTIONS if gesture in CONTINUOUS_GESTURES else config.DISCRETE_ACTIONS
        if action not in allowed:
            errors[gesture] = "Action is not allowed for this gesture."
            continue
        if action == "type_word" and not entry.get("value", "").strip():
            errors[gesture] = "type_word requires a non-empty value."
    return errors
