import tkinter as tk
import threading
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
        self.root = None
        self.settings_vars = {}
        self.mapping_vars = {}
        self.value_vars = {}
        self._ready = threading.Event()
        self._thread = None

    def _build(self) -> None:
        container = ttk.Frame(self.root, padding=12)
        container.pack(fill="both", expand=True)

        self._build_mapping_section(container)
        self._build_settings_section(
            container,
            "Detection",
            [
                "STABILITY_FRAMES",
                "PINCH_THRESHOLD",
                "PINCH_SMOOTHING_WINDOW",
                "OPEN_PALM_MIN_FINGERS",
                "THUMB_WRIST_MARGIN",
                "SHOW_CALIBRATION_EVERY_TIME",
            ],
        )
        self._build_settings_section(
            container,
            "Hardware",
            ["CAMERA_INDEX", "CAMERA_WIDTH", "CAMERA_HEIGHT"],
        )
        self._build_settings_section(
            container,
            "Action Behavior",
            [
                "COOLDOWN_SECONDS",
                "TYPEWRITE_INTERVAL_SECONDS",
                "SCROLL_DELTA_SCALE",
                "RESTART_DEBOUNCE_SECONDS",
            ],
        )

        buttons = ttk.Frame(container)
        buttons.pack(fill="x", pady=(12, 0))
        ttk.Button(buttons, text="Apply", command=self._apply).pack(side="right", padx=(8, 0))
        ttk.Button(buttons, text="Save", command=self._save).pack(side="right", padx=(8, 0))
        ttk.Button(buttons, text="Cancel", command=self.close).pack(side="right")

    def _build_mapping_section(self, parent) -> None:
        frame = ttk.LabelFrame(parent, text="Gesture Mappings", padding=10)
        frame.pack(fill="x", pady=(0, 12))
        for row, gesture in enumerate(["THUMBS_UP", "CLOSED_FIST", "OPEN_PALM", "PINCH", "UNKNOWN"]):
            ttk.Label(frame, text=gesture).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
            action_var = tk.StringVar(value=self.gesture_map.get(gesture, {}).get("action", "nothing"))
            value_var = tk.StringVar(value=self.gesture_map.get(gesture, {}).get("value", ""))
            choices = ("volume", "brightness", "scroll", "nothing") if gesture == "PINCH" else (
                "type_word",
                "mute_toggle",
                "media_play_pause",
                "media_next",
                "nothing",
            )
            ttk.Combobox(frame, textvariable=action_var, values=choices, state="readonly").grid(
                row=row, column=1, sticky="ew", padx=(0, 8), pady=4
            )
            ttk.Entry(frame, textvariable=value_var).grid(row=row, column=2, sticky="ew", pady=4)
            self.mapping_vars[gesture] = action_var
            self.value_vars[gesture] = value_var
        frame.columnconfigure(1, weight=1)
        frame.columnconfigure(2, weight=1)

    def _build_settings_section(self, parent, title: str, keys: list[str]) -> None:
        frame = ttk.LabelFrame(parent, text=title, padding=10)
        frame.pack(fill="x", pady=(0, 12))
        for row, key in enumerate(keys):
            ttk.Label(frame, text=key).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
            if isinstance(self.app_settings[key], bool):
                var = tk.BooleanVar(value=self.app_settings[key])
                ttk.Checkbutton(frame, variable=var).grid(row=row, column=1, sticky="w", pady=4)
            else:
                var = tk.StringVar(value=str(self.app_settings[key]))
                ttk.Entry(frame, textvariable=var).grid(row=row, column=1, sticky="ew", pady=4)
            self.settings_vars[key] = var
        frame.columnconfigure(1, weight=1)

    def _collect_settings(self) -> dict:
        raw = {key: var.get() for key, var in self.settings_vars.items()}
        return normalize_form_values(raw)

    def _collect_gesture_map(self) -> dict:
        return sanitize_gesture_map(
            {
                gesture: {
                    "action": self.mapping_vars[gesture].get(),
                    "value": self.value_vars[gesture].get(),
                }
                for gesture in self.mapping_vars
            }
        )

    def _apply(self) -> None:
        self._submit(close_on_success=False)

    def _save(self) -> None:
        self._submit(close_on_success=True)

    def _submit(self, close_on_success: bool) -> None:
        try:
            settings_payload = self._collect_settings()
        except ValueError as error:
            messagebox.showerror("Invalid Settings", str(error), parent=self.root)
            return
        gesture_map_payload = self._collect_gesture_map()
        self.on_apply(settings_payload, gesture_map_payload, close_on_success)

    def _build_root(self) -> None:
        self.root = tk.Tk()
        self.root.title("Gesture Control Settings")
        self.root.geometry("700x720")
        self.root.resizable(True, True)
        self.root.protocol("WM_DELETE_WINDOW", self._destroy_root)
        self.settings_vars = {}
        self.mapping_vars = {}
        self.value_vars = {}
        self._build()
        self._ready.set()
        self.root.mainloop()
        self.root = None

    def _show_existing(self) -> None:
        if self.root is None:
            return
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def _destroy_root(self) -> None:
        if self.root is None:
            return
        root = self.root
        self.root = None
        root.destroy()

    def is_open(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def show(self) -> None:
        if self.is_open():
            if self.root is not None:
                self.root.after(0, self._show_existing)
            return
        self._ready.clear()
        self._thread = threading.Thread(target=self._build_root, daemon=True)
        self._thread.start()
        self._ready.wait()

    def close(self) -> None:
        if self.root is None:
            return
        self.root.after(0, self._destroy_root)
