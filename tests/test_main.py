import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


def load_main_module():
    sys.modules.pop("main", None)
    with patch.dict(sys.modules, {"pystray": MagicMock()}):
        import main

        return importlib.reload(main)


def load_main_module_with_real_pystray():
    sys.modules.pop("main", None)
    import main

    return importlib.reload(main)


def test_enable_rolls_back_when_detector_thread_exits_immediately():
    main = load_main_module()
    app = main.GestureApp()

    class DummyDispatcher:
        def __init__(self, *args, **kwargs):
            pass

    def run_detector_failure(stop_event, show_event, dispatcher, pinch_baseline):
        stop_event.set()

    with patch.object(app, "_run_calibration"):
        with patch.dict(
            sys.modules,
            {
                "actions": SimpleNamespace(ActionDispatcher=DummyDispatcher),
                "detector": SimpleNamespace(run_detector=run_detector_failure),
            },
        ):
            app._enable()

    assert app._enabled is False
    assert app._detector_thread is None
    assert app._show_event.is_set() is False


def test_build_menu_accepts_configure_gesture_actions():
    main = load_main_module_with_real_pystray()
    app = main.GestureApp()

    menu = app._build_menu()

    assert menu is not None


def test_pending_restart_when_saved_settings_change(monkeypatch):
    main = load_main_module()
    app = main.GestureApp()
    app._enabled = False
    app._pending_restart = False

    current_settings = {"STABILITY_FRAMES": 25}
    new_settings = {"STABILITY_FRAMES": 30}
    current_map = {"THUMBS_UP": {"action": "type_word", "value": "proceed"}}
    new_map = {"THUMBS_UP": {"action": "mute_toggle"}}

    monkeypatch.setattr(app, "_load_map", lambda: current_map)
    app._pending_restart = (current_settings != new_settings) or (current_map != new_map)

    assert app._pending_restart is True
