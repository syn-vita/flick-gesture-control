import json
import logging
import threading
import time
import tkinter as tk
from tkinter import messagebox

import pystray
from PIL import Image, ImageDraw

import config
from settings_store import (
    gesture_map_changed,
    load_app_settings,
    load_gesture_map,
    restart_required,
    save_app_settings,
    save_gesture_map,
)
from settings_ui import SettingsWindow
from settings_validation import validate_app_settings, validate_gesture_map

logging.basicConfig(level=config.LOG_LEVEL)
logger = logging.getLogger(__name__)

GESTURE_MAP_PATH = "gesture_map.json"


def _make_icon(enabled: bool) -> Image.Image:
    icon = Image.new(
        "RGBA",
        (config.TRAY_ICON_SIZE, config.TRAY_ICON_SIZE),
        config.TRAY_ICON_TRANSPARENT_COLOR,
    )
    draw = ImageDraw.Draw(icon)
    color = config.TRAY_ICON_ENABLED_COLOR if enabled else config.TRAY_ICON_DISABLED_COLOR
    size = config.TRAY_ICON_SIZE - config.TRAY_ICON_MARGIN
    draw.ellipse((config.TRAY_ICON_MARGIN, config.TRAY_ICON_MARGIN, size, size), fill=color)
    return icon


class GestureApp:
    def __init__(self):
        self._enabled = False
        self._calibrated = False
        self._pending_restart = False
        self._stop_event = threading.Event()
        self._show_event = threading.Event()
        self._detector_thread = None
        self._dispatcher = None
        self._pinch_baseline = config.PINCH_THRESHOLD
        self._debounce_timer = None
        self._tray = None
        self._settings_window = None
        self._gesture_map_path = GESTURE_MAP_PATH
        self._app_settings_path = "app_settings.json"
        self._current_settings_snapshot = load_app_settings(self._app_settings_path)
        self._current_map_snapshot = load_gesture_map(self._gesture_map_path)

    def _load_map(self) -> dict:
        return load_gesture_map(self._gesture_map_path)

    def _save_map(self, gesture_map: dict) -> None:
        save_gesture_map(self._gesture_map_path, gesture_map)

    def _current_action(self, gesture: str) -> str:
        return self._load_map().get(gesture, {}).get("action", "nothing")

    def _build_menu(self):
        items = [
            pystray.MenuItem(
                "Disable" if self._enabled else "Enable",
                self._toggle_enabled,
            )
        ]
        if self._enabled:
            items.append(
                pystray.MenuItem(
                    "Hide Camera" if self._show_event.is_set() else "Show Camera",
                    self._toggle_camera,
                )
            )
        items.extend(
            [
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("Settings...", self._open_settings),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("Quit", self._quit),
            ]
        )
        return pystray.Menu(*items)

    def _prompt_word(self, gesture: str) -> str | None:
        result = {"value": None}
        done = threading.Event()

        def dialog():
            root = tk.Tk()
            root.title(f"Set word for {gesture}")
            root.geometry(f"{config.WORD_DIALOG_WIDTH}x{config.WORD_DIALOG_HEIGHT}")
            root.resizable(False, False)
            tk.Label(root, text="Type the word/phrase to send:").pack(pady=config.WORD_DIALOG_LABEL_PADY)
            entry = tk.Entry(root, width=config.WORD_DIALOG_ENTRY_WIDTH)
            entry.pack()
            entry.focus_set()
            tk.Button(
                root,
                text="OK",
                command=lambda: _finish(entry.get()),
            ).pack(side=tk.LEFT, padx=config.WORD_DIALOG_BUTTON_PADX, pady=config.WORD_DIALOG_LABEL_PADY)
            tk.Button(
                root,
                text="Cancel",
                command=lambda: _finish(None),
            ).pack(side=tk.RIGHT, padx=config.WORD_DIALOG_BUTTON_PADX)

            def _finish(value):
                result["value"] = value
                root.destroy()
                done.set()

            root.mainloop()

        threading.Thread(target=dialog, daemon=True).start()
        done.wait()
        return result["value"]

    def _ask_yes_no(self, title: str, prompt: str) -> bool:
        result = {"value": False}
        done = threading.Event()

        def dialog():
            root = tk.Tk()
            root.withdraw()
            result["value"] = messagebox.askyesno(title, prompt, parent=root)
            root.destroy()
            done.set()

        threading.Thread(target=dialog, daemon=True).start()
        done.wait()
        return result["value"]

    def _toggle_enabled(self, icon=None, item=None):
        if self._enabled:
            self._disable()
        else:
            self._enable()

    def _enable(self):
        if self._pending_restart and not self._ask_yes_no(
            "Pending Changes",
            "Gesture config has changed. Apply changes and start detection?",
        ):
            return
        self._pending_restart = False
        if not self._calibrated or config.SHOW_CALIBRATION_EVERY_TIME:
            self._run_calibration()
            self._calibrated = True
        from actions import ActionDispatcher
        from detector import run_detector

        runtime_settings = load_app_settings(self._app_settings_path)
        self._dispatcher = ActionDispatcher(GESTURE_MAP_PATH, self._pinch_baseline, runtime_settings=runtime_settings)
        self._stop_event.clear()
        self._show_event.set()
        self._enabled = True
        self._detector_thread = threading.Thread(
            target=run_detector,
            args=(self._stop_event, self._show_event, self._dispatcher, self._pinch_baseline, runtime_settings),
            daemon=True,
        )
        self._detector_thread.start()
        self._detector_thread.join(timeout=config.DETECTOR_STARTUP_CHECK_SECONDS)
        if self._stop_event.is_set() and not self._detector_thread.is_alive():
            logger.error("Detector stopped during startup")
            self._detector_thread = None
            self._dispatcher = None
            self._show_event.clear()
            self._enabled = False
        self._update_icon()

    def _disable(self):
        self._stop_event.set()
        self._show_event.clear()
        if self._detector_thread:
            self._detector_thread.join(timeout=config.DETECTOR_THREAD_JOIN_TIMEOUT_SECONDS)
            self._detector_thread = None
        self._enabled = False
        self._update_icon()

    def _toggle_camera(self, icon=None, item=None):
        if self._show_event.is_set():
            self._show_event.clear()
        else:
            self._show_event.set()
        self._update_icon()

    def _open_settings(self, icon=None, item=None):
        if self._settings_window and self._settings_window.is_open():
            self._settings_window.show()
            return
        settings = load_app_settings(self._app_settings_path)
        gesture_map = load_gesture_map(self._gesture_map_path)
        self._current_settings_snapshot = dict(settings)
        self._current_map_snapshot = dict(gesture_map)
        self._settings_window = SettingsWindow(settings, gesture_map, self._apply_settings)
        self._settings_window.show()

    def _apply_settings(self, settings_payload: dict, gesture_map_payload: dict, close_on_success: bool) -> None:
        settings_errors = validate_app_settings(settings_payload)
        map_errors = validate_gesture_map(gesture_map_payload)
        if settings_errors or map_errors:
            message = "\n".join(
                [f"{key}: {value}" for key, value in {**settings_errors, **map_errors}.items()]
            )
            messagebox.showerror("Invalid Settings", message)
            return

        save_app_settings(self._app_settings_path, settings_payload)
        save_gesture_map(self._gesture_map_path, gesture_map_payload)

        needs_restart = restart_required(self._current_settings_snapshot, settings_payload) or gesture_map_changed(
            self._current_map_snapshot, gesture_map_payload
        )
        self._current_settings_snapshot = dict(settings_payload)
        self._current_map_snapshot = dict(gesture_map_payload)
        self._pending_restart = needs_restart

        if needs_restart:
            self._schedule_restart_prompt()

        if close_on_success and self._settings_window:
            self._settings_window.close()
            self._settings_window = None

    def _run_calibration(self):
        from calibration import run_calibration

        result = {"baseline": config.PINCH_THRESHOLD}
        done = threading.Event()
        runtime_settings = load_app_settings(self._app_settings_path)

        def calibrate():
            result["baseline"] = run_calibration(runtime_settings=runtime_settings)
            done.set()

        threading.Thread(target=calibrate, daemon=True).start()
        done.wait()
        self._pinch_baseline = result["baseline"]
        logger.debug("pinch_baseline=%.4f", self._pinch_baseline)

    def _schedule_restart_prompt(self):
        if self._debounce_timer:
            self._debounce_timer.cancel()
        self._debounce_timer = threading.Timer(config.RESTART_DEBOUNCE_SECONDS, self._fire_restart_prompt)
        self._debounce_timer.daemon = True
        self._debounce_timer.start()

    def _fire_restart_prompt(self):
        if not self._pending_restart:
            return
        self._pending_restart = False
        if self._ask_yes_no(
            "Restart Detection",
            "Changes saved. Restart detection to apply?\n\nClick Yes to restart now, No to apply on next Enable.",
        ) and self._enabled:
            self._disable()
            time.sleep(config.DETECTOR_RESTART_DELAY_SECONDS)
            self._enable()

    def _update_icon(self):
        if not self._tray:
            return
        self._tray.icon = _make_icon(self._enabled)
        self._tray.menu = self._build_menu()
        self._tray.update_menu()

    def _quit(self, icon=None, item=None):
        if self._enabled:
            self._disable()
        if self._debounce_timer:
            self._debounce_timer.cancel()
        if self._tray:
            self._tray.stop()

    def run(self):
        self._tray = pystray.Icon("GestureControl", _make_icon(False), "Gesture Control", self._build_menu())
        self._tray.run()


if __name__ == "__main__":
    GestureApp().run()
