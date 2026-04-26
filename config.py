import logging

STABILITY_FRAMES = 15
COOLDOWN_SECONDS = 1.5
PINCH_THRESHOLD = 0.06
PINCH_SMOOTHING_WINDOW = 5
SHOW_CALIBRATION_EVERY_TIME = False
CAMERA_INDEX = 0
RESTART_DEBOUNCE_SECONDS = 1.5
LOG_LEVEL = logging.DEBUG
CALIBRATION_DURATION_SECONDS = 3.0
CALIBRATION_WINDOW_WIDTH = 640
CALIBRATION_WINDOW_HEIGHT = 480
CALIBRATION_PROGRESS_LENGTH = 400
CALIBRATION_FRAME_DELAY_MS = 15
CALIBRATION_MAX_HANDS = 1
CALIBRATION_MIN_DETECTION_CONFIDENCE = 0.7

GESTURE_LABELS = ["OPEN_PALM", "CLOSED_FIST", "THUMBS_UP", "PINCH", "UNKNOWN"]

DISCRETE_ACTIONS = [
    "type_word",
    "mute_toggle",
    "media_play_pause",
    "media_next",
    "nothing",
]
CONTINUOUS_ACTIONS = ["volume", "brightness", "scroll", "nothing"]

DEFAULT_GESTURE_MAP = {
    "THUMBS_UP": {"action": "type_word", "value": "proceed"},
    "CLOSED_FIST": {"action": "mute_toggle"},
    "OPEN_PALM": {"action": "nothing"},
    "PINCH": {"action": "volume"},
    "UNKNOWN": {"action": "nothing"},
}
