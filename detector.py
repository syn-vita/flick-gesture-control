import math

import config

_THUMB_TIP = 4
_THUMB_IP = 3
_INDEX_TIP = 8
_INDEX_PIP = 6
_MIDDLE_TIP = 12
_MIDDLE_PIP = 10
_RING_TIP = 16
_RING_PIP = 14
_PINKY_TIP = 20
_PINKY_PIP = 18


def _finger_extended(landmarks, tip_index: int, pip_index: int) -> bool:
    return landmarks[tip_index].y < landmarks[pip_index].y


def _thumb_extended(landmarks) -> bool:
    return landmarks[_THUMB_TIP].x > landmarks[_THUMB_IP].x


def _pinch_distance(landmarks) -> float:
    delta_x = landmarks[_THUMB_TIP].x - landmarks[_INDEX_TIP].x
    delta_y = landmarks[_THUMB_TIP].y - landmarks[_INDEX_TIP].y
    return math.sqrt((delta_x * delta_x) + (delta_y * delta_y))


def classify_gesture(landmarks, pinch_history):
    raw_distance = _pinch_distance(landmarks)
    pinch_history.append(raw_distance)
    smoothed_distance = sum(pinch_history) / len(pinch_history)

    if raw_distance < config.PINCH_THRESHOLD:
        return "PINCH", smoothed_distance

    thumb_up = _thumb_extended(landmarks)
    index_up = _finger_extended(landmarks, _INDEX_TIP, _INDEX_PIP)
    middle_up = _finger_extended(landmarks, _MIDDLE_TIP, _MIDDLE_PIP)
    ring_up = _finger_extended(landmarks, _RING_TIP, _RING_PIP)
    pinky_up = _finger_extended(landmarks, _PINKY_TIP, _PINKY_PIP)

    fingers_up = (index_up, middle_up, ring_up, pinky_up)

    if all(fingers_up) and thumb_up:
        return "OPEN_PALM", smoothed_distance
    if not any(fingers_up) and not thumb_up:
        return "CLOSED_FIST", smoothed_distance
    if thumb_up and not any(fingers_up):
        return "THUMBS_UP", smoothed_distance
    return "UNKNOWN", smoothed_distance
