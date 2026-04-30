from collections import deque
import threading
from unittest.mock import MagicMock
from unittest.mock import patch

import config
import pytest


def make_landmark(x=0.5, y=0.5, z=0.0):
    landmark = MagicMock()
    landmark.x = x
    landmark.y = y
    landmark.z = z
    return landmark


def make_landmarks(overrides=None):
    landmarks = [make_landmark() for _ in range(21)]
    if overrides:
        for index, (x, y) in overrides.items():
            landmarks[index].x = x
            landmarks[index].y = y
    return landmarks


def fresh_history():
    return deque(maxlen=config.PINCH_SMOOTHING_WINDOW)


WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


def test_open_palm():
    from detector import classify_gesture

    landmarks = make_landmarks(
        {
            WRIST: (0.5, 0.9),
            INDEX_MCP: (0.5, 0.6),
            INDEX_TIP: (0.5, 0.2),
            INDEX_PIP: (0.5, 0.5),
            MIDDLE_TIP: (0.5, 0.2),
            MIDDLE_PIP: (0.5, 0.5),
            RING_TIP: (0.5, 0.2),
            RING_PIP: (0.5, 0.5),
            PINKY_TIP: (0.5, 0.2),
            PINKY_PIP: (0.5, 0.5),
            THUMB_TIP: (0.9, 0.5),
            THUMB_IP: (0.7, 0.5),
        }
    )
    label, _ = classify_gesture(landmarks, fresh_history())
    assert label == "OPEN_PALM"


def test_closed_fist():
    from detector import classify_gesture

    landmarks = make_landmarks(
        {
            WRIST: (0.5, 0.9),
            INDEX_MCP: (0.5, 0.5),
            INDEX_TIP: (0.5, 0.8),
            INDEX_PIP: (0.5, 0.5),
            MIDDLE_TIP: (0.5, 0.8),
            MIDDLE_PIP: (0.5, 0.5),
            RING_TIP: (0.5, 0.8),
            RING_PIP: (0.5, 0.5),
            PINKY_TIP: (0.5, 0.8),
            PINKY_PIP: (0.5, 0.5),
            THUMB_TIP: (0.5, 0.5),
            THUMB_IP: (0.7, 0.5),
        }
    )
    label, _ = classify_gesture(landmarks, fresh_history())
    assert label == "CLOSED_FIST"


def test_thumbs_up():
    from detector import classify_gesture

    landmarks = make_landmarks(
        {
            WRIST: (0.5, 0.9),
            INDEX_MCP: (0.5, 0.6),
            INDEX_TIP: (0.5, 0.8),
            INDEX_PIP: (0.5, 0.5),
            MIDDLE_TIP: (0.5, 0.8),
            MIDDLE_PIP: (0.5, 0.5),
            RING_TIP: (0.5, 0.8),
            RING_PIP: (0.5, 0.5),
            PINKY_TIP: (0.5, 0.8),
            PINKY_PIP: (0.5, 0.5),
            THUMB_TIP: (0.9, 0.2),
            THUMB_IP: (0.7, 0.5),
        }
    )
    label, _ = classify_gesture(landmarks, fresh_history())
    assert label == "THUMBS_UP"


def test_pinch_detected_first():
    from detector import classify_gesture

    landmarks = make_landmarks(
        {
            WRIST: (0.5, 0.9),
            INDEX_MCP: (0.5, 0.6),
            THUMB_TIP: (0.5, 0.5),
            INDEX_TIP: (0.502, 0.5),
            INDEX_PIP: (0.5, 0.7),
            MIDDLE_TIP: (0.5, 0.2),
            MIDDLE_PIP: (0.5, 0.5),
            RING_TIP: (0.5, 0.2),
            RING_PIP: (0.5, 0.5),
            PINKY_TIP: (0.5, 0.2),
            PINKY_PIP: (0.5, 0.5),
        }
    )
    label, distance = classify_gesture(landmarks, fresh_history())
    assert label == "PINCH"
    assert distance < config.PINCH_THRESHOLD


def test_pinch_distance_smoothed():
    from detector import classify_gesture

    history = fresh_history()
    landmarks = make_landmarks(
        {
            WRIST: (0.5, 0.9),
            INDEX_MCP: (0.5, 0.6),
            THUMB_TIP: (0.5, 0.5),
            INDEX_TIP: (0.502, 0.5),
            INDEX_PIP: (0.5, 0.7),
            MIDDLE_TIP: (0.5, 0.8),
            MIDDLE_PIP: (0.5, 0.5),
            RING_TIP: (0.5, 0.8),
            RING_PIP: (0.5, 0.5),
            PINKY_TIP: (0.5, 0.8),
            PINKY_PIP: (0.5, 0.5),
        }
    )
    for _ in range(5):
        label, distance = classify_gesture(landmarks, history)
    assert label == "PINCH"
    assert isinstance(distance, float)


def test_classify_gesture_uses_runtime_pinch_threshold():
    from detector import classify_gesture

    history = fresh_history()
    landmarks = make_landmarks(
        {
            THUMB_TIP: (0.5, 0.5),
            INDEX_TIP: (0.61, 0.5),
            INDEX_PIP: (0.5, 0.7),
            MIDDLE_TIP: (0.5, 0.8),
            MIDDLE_PIP: (0.5, 0.5),
            RING_TIP: (0.5, 0.8),
            RING_PIP: (0.5, 0.5),
            PINKY_TIP: (0.5, 0.8),
            PINKY_PIP: (0.5, 0.5),
        }
    )

    label, _ = classify_gesture(
        landmarks,
        history,
        runtime_settings={"PINCH_THRESHOLD": 0.12},
    )

    assert label == "PINCH"


def test_classify_gesture_uses_runtime_open_palm_threshold():
    from detector import classify_gesture

    history = fresh_history()
    landmarks = make_landmarks(
        {
            INDEX_TIP: (0.5, 0.2),
            INDEX_PIP: (0.5, 0.5),
            MIDDLE_TIP: (0.5, 0.2),
            MIDDLE_PIP: (0.5, 0.5),
            RING_TIP: (0.5, 0.2),
            RING_PIP: (0.5, 0.5),
            PINKY_TIP: (0.5, 0.8),
            PINKY_PIP: (0.5, 0.5),
            THUMB_TIP: (0.9, 0.2),
            THUMB_IP: (0.7, 0.4),
            WRIST: (0.5, 0.9),
        }
    )

    label, _ = classify_gesture(
        landmarks,
        history,
        runtime_settings={"OPEN_PALM_MIN_FINGERS": 3, "THUMB_WRIST_MARGIN": 0.01},
    )

    assert label == "OPEN_PALM"


def test_pinch_is_detected_when_index_is_rotated_sideways():
    from detector import classify_gesture

    landmarks = make_landmarks(
        {
            WRIST: (0.2, 0.5),
            INDEX_MCP: (0.4, 0.5),
            INDEX_PIP: (0.55, 0.5),
            INDEX_TIP: (0.68, 0.5),
            THUMB_IP: (0.65, 0.62),
            THUMB_TIP: (0.67, 0.52),
            MIDDLE_TIP: (0.38, 0.55),
            MIDDLE_PIP: (0.42, 0.5),
            RING_TIP: (0.34, 0.58),
            RING_PIP: (0.4, 0.55),
            PINKY_TIP: (0.3, 0.6),
            PINKY_PIP: (0.36, 0.58),
        }
    )

    label, _ = classify_gesture(landmarks, fresh_history())

    assert label == "PINCH"


def test_open_palm_is_detected_when_hand_is_rotated():
    from detector import classify_gesture

    landmarks = make_landmarks(
        {
            WRIST: (0.2, 0.5),
            INDEX_MCP: (0.35, 0.35),
            INDEX_PIP: (0.55, 0.35),
            INDEX_TIP: (0.8, 0.36),
            MIDDLE_PIP: (0.58, 0.45),
            MIDDLE_TIP: (0.84, 0.46),
            RING_PIP: (0.58, 0.55),
            RING_TIP: (0.84, 0.56),
            PINKY_PIP: (0.55, 0.65),
            PINKY_TIP: (0.78, 0.66),
            THUMB_IP: (0.32, 0.62),
            THUMB_TIP: (0.46, 0.76),
        }
    )

    label, _ = classify_gesture(landmarks, fresh_history())

    assert label == "OPEN_PALM"


def test_predict_label_uses_model_output():
    from detector import classify_gesture

    history = fresh_history()
    landmarks = make_landmarks(
        {
            WRIST: (0.5, 0.9),
            INDEX_MCP: (0.5, 0.6),
            INDEX_TIP: (0.5, 0.8),
            INDEX_PIP: (0.5, 0.5),
            MIDDLE_TIP: (0.5, 0.8),
            MIDDLE_PIP: (0.5, 0.5),
            RING_TIP: (0.5, 0.8),
            RING_PIP: (0.5, 0.5),
            PINKY_TIP: (0.5, 0.8),
            PINKY_PIP: (0.5, 0.5),
            THUMB_TIP: (0.9, 0.2),
            THUMB_IP: (0.7, 0.5),
        }
    )
    model = MagicMock()
    model.predict_gesture.return_value = ("THUMBS_UP", 0.94)

    label, pinch_distance = classify_gesture(landmarks, history, model=model)

    assert label == "THUMBS_UP"
    assert pinch_distance == pytest.approx(0.7211102550927979)
    model.predict_gesture.assert_called_once_with(landmarks)


def test_predict_label_returns_unknown_when_model_predicts_unknown():
    from detector import classify_gesture

    history = fresh_history()
    landmarks = make_landmarks(
        {
            THUMB_TIP: (0.5, 0.5),
            INDEX_TIP: (0.56, 0.5),
        }
    )
    model = MagicMock()
    model.predict_gesture.return_value = ("UNKNOWN", 0.42)

    label, pinch_distance = classify_gesture(landmarks, history, model=model)

    assert label == "UNKNOWN"
    assert pinch_distance == pytest.approx(0.06)
    model.predict_gesture.assert_called_once_with(landmarks)


def test_predict_label_rejects_unexpected_model_label():
    from detector import classify_gesture

    history = fresh_history()
    landmarks = make_landmarks(
        {
            THUMB_TIP: (0.5, 0.5),
            INDEX_TIP: (0.56, 0.5),
        }
    )
    model = MagicMock()
    model.predict_gesture.return_value = ("WAVE", 0.88)

    label, pinch_distance = classify_gesture(landmarks, history, model=model)

    assert label == "UNKNOWN"
    assert pinch_distance == pytest.approx(0.06)
    model.predict_gesture.assert_called_once_with(landmarks)


def test_predict_label_rejects_model_pinch_when_runtime_threshold_not_met():
    from detector import classify_gesture

    history = fresh_history()
    landmarks = make_landmarks(
        {
            WRIST: (0.5, 0.9),
            INDEX_MCP: (0.5, 0.6),
            INDEX_PIP: (0.5, 0.7),
            INDEX_TIP: (0.62, 0.7),
            THUMB_TIP: (0.5, 0.5),
        }
    )
    model = MagicMock()
    model.predict_gesture.return_value = ("PINCH", 0.96)

    label, pinch_distance = classify_gesture(
        landmarks,
        history,
        runtime_settings={"PINCH_THRESHOLD": 0.05},
        model=model,
    )

    assert label == "UNKNOWN"
    assert pinch_distance == pytest.approx(0.23323807579381203)
    model.predict_gesture.assert_called_once_with(landmarks)


def test_predict_label_rejects_model_open_palm_when_runtime_settings_not_met():
    from detector import classify_gesture

    history = fresh_history()
    landmarks = make_landmarks(
        {
            WRIST: (0.5, 0.9),
            INDEX_MCP: (0.5, 0.6),
            INDEX_PIP: (0.5, 0.5),
            INDEX_TIP: (0.5, 0.2),
            MIDDLE_PIP: (0.5, 0.5),
            MIDDLE_TIP: (0.5, 0.2),
            RING_PIP: (0.5, 0.5),
            RING_TIP: (0.5, 0.2),
            PINKY_PIP: (0.5, 0.5),
            PINKY_TIP: (0.5, 0.8),
            THUMB_IP: (0.7, 0.4),
            THUMB_TIP: (0.9, 0.86),
        }
    )
    model = MagicMock()
    model.predict_gesture.return_value = ("OPEN_PALM", 0.91)

    label, _ = classify_gesture(
        landmarks,
        history,
        runtime_settings={"OPEN_PALM_MIN_FINGERS": 3, "THUMB_WRIST_MARGIN": 0.01},
        model=model,
    )

    assert label == "UNKNOWN"
    model.predict_gesture.assert_called_once_with(landmarks)


def test_predict_label_rejects_model_closed_fist_on_open_hand_landmarks():
    from detector import classify_gesture

    history = fresh_history()
    landmarks = make_landmarks(
        {
            WRIST: (0.5, 0.9),
            INDEX_MCP: (0.5, 0.6),
            INDEX_PIP: (0.5, 0.5),
            INDEX_TIP: (0.5, 0.2),
            MIDDLE_PIP: (0.5, 0.5),
            MIDDLE_TIP: (0.5, 0.2),
            RING_PIP: (0.5, 0.5),
            RING_TIP: (0.5, 0.2),
            PINKY_PIP: (0.5, 0.5),
            PINKY_TIP: (0.5, 0.2),
            THUMB_IP: (0.7, 0.5),
            THUMB_TIP: (0.9, 0.2),
        }
    )
    model = MagicMock()
    model.predict_gesture.return_value = ("CLOSED_FIST", 0.9)

    label, _ = classify_gesture(landmarks, history, model=model)

    assert label == "UNKNOWN"
    model.predict_gesture.assert_called_once_with(landmarks)


def test_predict_label_accepts_model_closed_fist_for_closed_hand_landmarks():
    from detector import classify_gesture

    history = fresh_history()
    landmarks = make_landmarks(
        {
            WRIST: (0.5, 0.9),
            INDEX_MCP: (0.5, 0.5),
            INDEX_PIP: (0.5, 0.5),
            INDEX_TIP: (0.5, 0.8),
            MIDDLE_PIP: (0.5, 0.5),
            MIDDLE_TIP: (0.5, 0.8),
            RING_PIP: (0.5, 0.5),
            RING_TIP: (0.5, 0.8),
            PINKY_PIP: (0.5, 0.5),
            PINKY_TIP: (0.5, 0.8),
            THUMB_IP: (0.7, 0.5),
            THUMB_TIP: (0.5, 0.5),
        }
    )
    model = MagicMock()
    model.predict_gesture.return_value = ("CLOSED_FIST", 0.93)

    label, pinch_distance = classify_gesture(landmarks, history, model=model)

    assert label == "CLOSED_FIST"
    assert pinch_distance == pytest.approx(0.30000000000000004)
    model.predict_gesture.assert_called_once_with(landmarks)


def test_draw_overlay_uses_runtime_stability_threshold_text():
    frame = MagicMock()
    frame.shape = (480, 640, 3)
    dispatcher = MagicMock()
    dispatcher.get_volume_percent.return_value = 50
    drawn_text = []

    def capture_text(_frame, text, *_args, **_kwargs):
        drawn_text.append(text)

    with (
        patch("detector.cv2.getTextSize", return_value=((120, 20), 0)),
        patch("detector.cv2.rectangle"),
        patch("detector.cv2.putText", side_effect=capture_text),
    ):
        from detector import _draw_overlay

        _draw_overlay(
            frame,
            "OPEN_PALM",
            2,
            dispatcher,
            stability_threshold=5,
        )

    assert "Stability: 2/5" in drawn_text


def test_run_detector_loads_model_once_and_passes_it_to_classify_gesture():
    stop_event = threading.Event()
    show_event = threading.Event()
    dispatcher = MagicMock()
    dispatcher.get_volume_percent.return_value = 50

    capture = MagicMock()
    capture.isOpened.return_value = True
    capture.read.side_effect = [
        (True, MagicMock()),
        (False, None),
    ]

    landmarker = MagicMock()
    landmarks = make_landmarks()
    landmarker.detect_for_video.side_effect = [
        MagicMock(hand_landmarks=[landmarks]),
        MagicMock(hand_landmarks=[]),
    ]

    model = MagicMock()

    def classify_side_effect(seen_landmarks, history, runtime_settings=None, model=None):
        stop_event.set()
        assert seen_landmarks is landmarks
        assert model is not None
        assert model is model_instance
        return "UNKNOWN", 0.0

    model_instance = model

    with (
        patch("detector._build_landmarker", return_value=landmarker),
        patch("detector.load_gesture_model", return_value=model_instance) as load_model,
        patch("detector.cv2.VideoCapture", return_value=capture),
        patch("detector.cv2.cvtColor", return_value=MagicMock()),
        patch("detector._mp_image", return_value=MagicMock()),
        patch("detector._draw_hand_landmarks"),
        patch("detector.cv2.waitKey", return_value=0),
        patch("detector.cv2.destroyAllWindows"),
        patch("detector.classify_gesture", side_effect=classify_side_effect) as classify_mock,
    ):
        from detector import run_detector

        run_detector(stop_event, show_event, dispatcher)

    load_model.assert_called_once_with()
    classify_mock.assert_called_once()
