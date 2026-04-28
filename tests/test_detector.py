from collections import deque
from unittest.mock import MagicMock

import config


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
