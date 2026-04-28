import logging
import math
import time

import cv2
import mediapipe as mp

import config

logger = logging.getLogger(__name__)

_HandLandmarker = mp.tasks.vision.HandLandmarker
_HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
_VisionRunningMode = mp.tasks.vision.RunningMode
_BaseOptions = mp.tasks.BaseOptions
_mp_image = mp.Image
_mp_image_format = mp.ImageFormat

_THUMB_TIP = 4
_INDEX_TIP = 8

_WINDOW_NAME = "Calibration — Hold open hand in front of camera"


def _setting(runtime_settings: dict | None, key: str, default):
    if runtime_settings is None:
        return default
    return runtime_settings.get(key, default)


def run_calibration(runtime_settings: dict | None = None) -> float:
    """
    Open an OpenCV calibration window, sample thumb-index distance for
    CALIBRATION_DURATION_SECONDS, and return the average as pinch_baseline.
    Returns PINCH_THRESHOLD on failure.
    Safe to call from any thread — uses only OpenCV, no Tkinter.
    """
    camera_index = _setting(runtime_settings, "CAMERA_INDEX", config.CAMERA_INDEX)
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        logger.error("Calibration: cannot open camera %d", camera_index)
        return config.PINCH_THRESHOLD
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, _setting(runtime_settings, "CAMERA_WIDTH", config.CAMERA_WIDTH))
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, _setting(runtime_settings, "CAMERA_HEIGHT", config.CAMERA_HEIGHT))

    try:
        options = _HandLandmarkerOptions(
            base_options=_BaseOptions(model_asset_path=config.HAND_LANDMARKER_MODEL_PATH),
            running_mode=_VisionRunningMode.VIDEO,
            num_hands=config.CALIBRATION_MAX_HANDS,
            min_hand_detection_confidence=config.CALIBRATION_MIN_DETECTION_CONFIDENCE,
        )
        landmarker = _HandLandmarker.create_from_options(options)
    except Exception as e:
        logger.error("Calibration: failed to create HandLandmarker: %s", e)
        capture.release()
        return config.PINCH_THRESHOLD

    samples = []
    start_time = None  # set when user presses SPACE

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                logger.warning("Calibration: frame read failed, skipping")
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = _mp_image(image_format=_mp_image_format.SRGB, data=frame_rgb)
            timestamp_ms = int(time.time() * 1000)
            result = landmarker.detect_for_video(mp_img, timestamp_ms)

            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                _draw_hand_landmarks(frame, landmarks)

            if start_time is None:
                status = "Hold open hand in frame, then press SPACE to start"
                _draw_calibration_overlay(frame, status, 0.0)
                cv2.imshow(_WINDOW_NAME, frame)
                key = cv2.waitKey(config.CALIBRATION_FRAME_DELAY_MS) & 0xFF
                if key == ord(" "):
                    start_time = time.time()
                continue

            elapsed = time.time() - start_time
            remaining = max(0.0, config.CALIBRATION_DURATION_SECONDS - elapsed)

            if result.hand_landmarks:
                samples.append(_thumb_index_distance(result.hand_landmarks[0]))
                status = f"Sampling... {remaining:.1f}s remaining"
            else:
                status = f"No hand detected — {remaining:.1f}s remaining"

            _draw_calibration_overlay(frame, status, elapsed)
            cv2.imshow(_WINDOW_NAME, frame)
            cv2.waitKey(config.CALIBRATION_FRAME_DELAY_MS)

            if elapsed >= config.CALIBRATION_DURATION_SECONDS:
                break
    finally:
        capture.release()
        landmarker.close()
        cv2.destroyWindow(_WINDOW_NAME)

    if samples:
        baseline = sum(samples) / len(samples)
        logger.debug("Calibration: %d samples, baseline=%.4f", len(samples), baseline)
        return baseline

    logger.warning("Calibration: no samples collected, using fallback threshold")
    return config.PINCH_THRESHOLD


def _thumb_index_distance(landmarks) -> float:
    thumb_tip = landmarks[_THUMB_TIP]
    index_tip = landmarks[_INDEX_TIP]
    return math.hypot(thumb_tip.x - index_tip.x, thumb_tip.y - index_tip.y)


def _draw_hand_landmarks(frame, landmarks) -> None:
    h, w = frame.shape[:2]
    connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
    for conn in connections:
        start = landmarks[conn.start]
        end = landmarks[conn.end]
        cv2.line(
            frame,
            (int(start.x * w), int(start.y * h)),
            (int(end.x * w), int(end.y * h)),
            (255, 255, 255),
            1,
        )
    for lm in landmarks:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (0, 255, 0), 2)


def _draw_calibration_overlay(frame, status: str, elapsed: float) -> None:
    h, w = frame.shape[:2]
    pct = min(elapsed / config.CALIBRATION_DURATION_SECONDS, 1.0)
    bar_w = int(w * pct)

    cv2.rectangle(frame, (0, h - 16), (w, h), (40, 40, 40), -1)
    cv2.rectangle(frame, (0, h - 16), (bar_w, h), (0, 200, 0), -1)

    cv2.rectangle(frame, (0, 0), (w, 32), (0, 0, 0), -1)
    cv2.putText(frame, status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
