import tkinter as tk
from tkinter import messagebox, ttk


INT_FIELDS = {
    "STABILITY_FRAMES",
    "PINCH_SMOOTHING_WINDOW",
    "OPEN_PALM_MIN_FINGERS",
    "CAMERA_INDEX",
    "CAMERA_WIDTH",
    "CAMERA_HEIGHT",
    "SCROLL_DELTA_SCALE",
}

FLOAT_FIELDS = {
    "PINCH_THRESHOLD",
    "THUMB_WRIST_MARGIN",
    "COOLDOWN_SECONDS",
    "TYPEWRITE_INTERVAL_SECONDS",
    "RESTART_DEBOUNCE_SECONDS",
}


def normalize_form_values(raw_settings: dict) -> dict:
    normalized = {}
    for key, value in raw_settings.items():
        if key in INT_FIELDS:
            normalized[key] = int(value)
        elif key in FLOAT_FIELDS:
            normalized[key] = float(value)
        else:
            normalized[key] = value
    return normalized


def sanitize_gesture_map(gesture_map: dict) -> dict:
    cleaned = {}
    for gesture, entry in gesture_map.items():
        action = entry.get("action", "nothing")
        if action == "type_word":
            cleaned[gesture] = {"action": action, "value": entry.get("value", "").strip()}
        else:
            cleaned[gesture] = {"action": action}
    return cleaned


class SettingsWindow:
    def __init__(self, app_settings: dict, gesture_map: dict, on_apply):
        self.app_settings = dict(app_settings)
        self.gesture_map = dict(gesture_map)
        self.on_apply = on_apply
        self.root = tk.Toplevel()
        self.root.title("Gesture Control Settings")
        self.root.geometry("700x720")
        self.root.resizable(True, True)

    def show(self) -> None:
        self.root.deiconify()
        self.root.lift()

    def close(self) -> None:
        self.root.destroy()
