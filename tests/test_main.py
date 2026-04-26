import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


def load_main_module():
    sys.modules.pop("main", None)
    with patch.dict(sys.modules, {"pystray": MagicMock()}):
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
