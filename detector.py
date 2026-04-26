import math
import threading
import time
from collections import deque
import logging

import cv2
import mediapipe as mp

import config

logger = logging.getLogger(__name__)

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

_HandLandmarker = mp.tasks.vision.HandLandmarker
_HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
_HandLandmarksConnections = mp.tasks.vision.HandLandmarksConnections
_VisionRunningMode = mp.tasks.vision.RunningMode
_BaseOptions = mp.tasks.BaseOptions
_DrawingSpec = mp.tasks.vision.drawing_utils.DrawingSpec
_mp_image = mp.Image
_mp_image_format = mp.ImageFormat


def _finger_extended(landmarks, tip_index: int, pip_index: int) -> bool:
    return landmarks[tip_index].y < landmarks[pip_index].y


def _thumb_extended(landmarks, is_right_hand: bool) -> bool:
    # Right hand: thumb tip is to the right of IP joint (higher X)
    # Left hand: thumb tip is to the left of IP joint (lower X)
    if is_right_hand:
        return landmarks[_THUMB_TIP].x > landmarks[_THUMB_IP].x
    return landmarks[_THUMB_TIP].x < landmarks[_THUMB_IP].x


def _pinch_distance(landmarks) -> float:
    delta_x = landmarks[_THUMB_TIP].x - landmarks[_INDEX_TIP].x
    delta_y = landmarks[_THUMB_TIP].y - landmarks[_INDEX_TIP].y
    return math.hypot(delta_x, delta_y)


def classify_gesture(landmarks, pinch_history, is_right_hand: bool = True):
    raw_distance = _pinch_distance(landmarks)
    pinch_history.append(raw_distance)
    smoothed_distance = sum(pinch_history) / len(pinch_history)

    if raw_distance < config.PINCH_THRESHOLD:
        return "PINCH", smoothed_distance

    thumb_up = _thumb_extended(landmarks, is_right_hand)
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


def _build_landmarker(running_mode):
    options = _HandLandmarkerOptions(
        base_options=_BaseOptions(model_asset_path=config.HAND_LANDMARKER_MODEL_PATH),
        running_mode=running_mode,
        num_hands=config.DETECTOR_MAX_HANDS,
        min_hand_detection_confidence=config.DETECTOR_MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=config.DETECTOR_MIN_TRACKING_CONFIDENCE,
        min_tracking_confidence=config.DETECTOR_MIN_TRACKING_CONFIDENCE,
    )
    return _HandLandmarker.create_from_options(options)


def _draw_hand_landmarks(frame, landmarks):
    h, w = frame.shape[:2]
    connections = _HandLandmarksConnections.HAND_CONNECTIONS
    landmark_spec = _DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3)
    connection_spec = _DrawingSpec(color=(255, 255, 255), thickness=1)
    for conn in connections:
        start = landmarks[conn.start]
        end = landmarks[conn.end]
        sx, sy = int(start.x * w), int(start.y * h)
        ex, ey = int(end.x * w), int(end.y * h)
        cv2.line(frame, (sx, sy), (ex, ey), connection_spec.color, connection_spec.thickness)
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), landmark_spec.circle_radius, landmark_spec.color, landmark_spec.thickness)


def run_detector(
    stop_event: threading.Event,
    show_event: threading.Event,
    dispatcher,
    pinch_baseline: float = None,
):
    _ = pinch_baseline

    try:
        landmarker = _build_landmarker(_VisionRunningMode.VIDEO)
    except Exception as e:
        logger.error("Failed to create HandLandmarker: %s", e)
        stop_event.set()
        return

    capture = cv2.VideoCapture(config.CAMERA_INDEX)
    if not capture.isOpened():
        logger.error("Cannot open camera index %d", config.CAMERA_INDEX)
        stop_event.set()
        landmarker.close()
        return
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)

    pinch_history = deque(maxlen=config.PINCH_SMOOTHING_WINDOW)
    stability_counter = 0
    last_label = "UNKNOWN"

    try:
        while not stop_event.is_set():
            ok, frame = capture.read()
            if not ok:
                logger.warning("Frame capture failed, skipping")
                continue

            label = "UNKNOWN"
            pinch_distance = 0.0
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = _mp_image(image_format=_mp_image_format.SRGB, data=frame_rgb)
            timestamp_ms = int(time.time() * 1000)
            result = landmarker.detect_for_video(mp_img, timestamp_ms)

            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                _draw_hand_landmarks(frame, landmarks)
                # Handedness is from image perspective (mirrored), so "Left" = user's right hand
                hand_label = result.handedness[0][0].category_name if result.handedness else "Left"
                is_right_hand = (hand_label == "Left")
                label, pinch_distance = classify_gesture(landmarks, pinch_history, is_right_hand)

            if label == last_label:
                stability_counter = min(stability_counter + 1, config.STABILITY_FRAMES)
            else:
                stability_counter = 0
                last_label = label

            if label == "PINCH":
                dispatcher.dispatch(label, pinch_distance)
            elif stability_counter >= config.STABILITY_FRAMES:
                dispatcher.dispatch(label, pinch_distance)

            if show_event.is_set():
                _draw_overlay(frame, label, stability_counter, dispatcher)
                cv2.imshow(config.DETECTOR_WINDOW_NAME, frame)
                key = cv2.waitKey(config.DETECTOR_FRAME_DELAY_MS) & 0xFF
                if key in (ord("q"), ord("Q")):
                    show_event.clear()
                    cv2.destroyAllWindows()
            else:
                cv2.waitKey(config.DETECTOR_FRAME_DELAY_MS)
    finally:
        capture.release()
        cv2.destroyAllWindows()
        landmarker.close()
        logger.debug("Detector loop stopped")


def _draw_overlay(frame, label: str, stability_counter: int, dispatcher) -> None:
    height, width = frame.shape[:2]
    panel_x = config.OVERLAY_PANEL_PADDING
    panel_y = config.OVERLAY_PANEL_PADDING
    panel_text_x = panel_x + (config.OVERLAY_PANEL_PADDING // 2)

    (label_width, label_height), _ = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        config.OVERLAY_TEXT_SCALE_LARGE,
        config.OVERLAY_TEXT_THICKNESS_LARGE,
    )
    cv2.rectangle(
        frame,
        (panel_x, panel_y),
        (
            panel_x + label_width + config.OVERLAY_PANEL_PADDING,
            panel_y + label_height + (config.OVERLAY_PANEL_PADDING + config.OVERLAY_PANEL_EXTRA_HEIGHT),
        ),
        config.OVERLAY_COLOR_BLACK,
        config.DRAW_FILLED,
    )
    cv2.putText(
        frame,
        label,
        (panel_text_x, panel_y + label_height + (config.OVERLAY_PANEL_PADDING // 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        config.OVERLAY_TEXT_SCALE_LARGE,
        config.OVERLAY_COLOR_WHITE,
        config.OVERLAY_TEXT_THICKNESS_LARGE,
    )

    if label != "PINCH":
        stability_text = f"Stability: {stability_counter}/{config.STABILITY_FRAMES}"
        (stability_width, _), _ = cv2.getTextSize(
            stability_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            config.OVERLAY_TEXT_SCALE_MEDIUM,
            config.OVERLAY_TEXT_THICKNESS_SMALL,
        )
        cv2.putText(
            frame,
            stability_text,
            (width - stability_width - config.OVERLAY_HINT_BOTTOM, config.OVERLAY_STABILITY_TOP),
            cv2.FONT_HERSHEY_SIMPLEX,
            config.OVERLAY_TEXT_SCALE_MEDIUM,
            config.OVERLAY_COLOR_WHITE,
            config.OVERLAY_TEXT_THICKNESS_SMALL,
        )

    volume_text = f"Volume: {dispatcher.get_volume_percent()}%"
    cv2.putText(
        frame,
        volume_text,
        (config.OVERLAY_HINT_BOTTOM, height - config.OVERLAY_VOLUME_BOTTOM),
        cv2.FONT_HERSHEY_SIMPLEX,
        config.OVERLAY_TEXT_SCALE_MEDIUM,
        config.OVERLAY_COLOR_WHITE,
        config.OVERLAY_TEXT_THICKNESS_SMALL,
    )

    (hint_width, _), _ = cv2.getTextSize(
        config.OVERLAY_HINT_TEXT,
        cv2.FONT_HERSHEY_SIMPLEX,
        config.OVERLAY_TEXT_SCALE_SMALL,
        config.OVERLAY_TEXT_THICKNESS_SMALL,
    )
    cv2.putText(
        frame,
        config.OVERLAY_HINT_TEXT,
        (width - hint_width - config.OVERLAY_HINT_BOTTOM, height - config.OVERLAY_HINT_BOTTOM),
        cv2.FONT_HERSHEY_SIMPLEX,
        config.OVERLAY_TEXT_SCALE_SMALL,
        config.OVERLAY_COLOR_HINT,
        config.OVERLAY_TEXT_THICKNESS_SMALL,
    )
