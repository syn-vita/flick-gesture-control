import logging
import math
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import mediapipe as mp
from PIL import Image, ImageTk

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


def run_calibration() -> float:
    """
    Open a calibration window, sample thumb-index distance, and return
    the average baseline distance for later pinch normalization.
    """
    capture = cv2.VideoCapture(config.CAMERA_INDEX)
    if not capture.isOpened():
        _show_camera_error()
        return config.PINCH_THRESHOLD

    try:
        options = _HandLandmarkerOptions(
            base_options=_BaseOptions(model_asset_path=config.HAND_LANDMARKER_MODEL_PATH),
            running_mode=_VisionRunningMode.VIDEO,
            num_hands=config.CALIBRATION_MAX_HANDS,
            min_hand_detection_confidence=config.CALIBRATION_MIN_DETECTION_CONFIDENCE,
        )
        landmarker = _HandLandmarker.create_from_options(options)
    except Exception as e:
        logger.error("Failed to create HandLandmarker for calibration: %s", e)
        capture.release()
        return config.PINCH_THRESHOLD

    root = tk.Tk()
    root.title("Calibration")
    root.resizable(False, False)

    tk.Label(root, text="Hold your open hand in front of the camera").pack(
        pady=config.CALIBRATION_TITLE_PADY
    )

    camera_label = tk.Label(root)
    camera_label.pack()

    status_var = tk.StringVar(value="Sampling...")
    tk.Label(root, textvariable=status_var).pack(pady=config.CALIBRATION_STATUS_PADY)

    progress_var = tk.DoubleVar(value=0.0)
    ttk.Progressbar(
        root,
        variable=progress_var,
        maximum=config.PERCENT_SCALE,
        length=config.CALIBRATION_PROGRESS_LENGTH,
    ).pack(pady=config.CALIBRATION_TITLE_PADY)

    samples = []
    start_time = time.time()
    finished = {"done": False}

    def cleanup():
        if finished["done"]:
            return
        finished["done"] = True
        capture.release()
        landmarker.close()
        root.destroy()

    def finish():
        elapsed = time.time() - start_time
        if samples:
            baseline = sum(samples) / len(samples)
            logger.debug("Calibration collected %d samples", len(samples))
        else:
            baseline = config.PINCH_THRESHOLD
            logger.warning("Calibration finished without samples, using fallback threshold")
        status_var.set(f"Done in {elapsed:.1f}s")
        root.after(config.CALIBRATION_FRAME_DELAY_MS, cleanup)
        root.baseline = baseline

    def update_frame():
        if finished["done"]:
            return

        elapsed = time.time() - start_time
        progress = min(
            (elapsed / config.CALIBRATION_DURATION_SECONDS) * config.PERCENT_SCALE,
            config.PERCENT_SCALE,
        )
        progress_var.set(progress)

        ok, frame = capture.read()
        if not ok:
            logger.warning("Calibration frame capture failed")
            status_var.set("Camera read failed, retrying...")
            root.after(config.CALIBRATION_FRAME_DELAY_MS, update_frame)
            return

        frame = cv2.resize(
            frame,
            (config.CALIBRATION_WINDOW_WIDTH, config.CALIBRATION_WINDOW_HEIGHT),
        )
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = _mp_image(image_format=_mp_image_format.SRGB, data=frame_rgb)
        timestamp_ms = int(time.time() * 1000)
        result = landmarker.detect_for_video(mp_img, timestamp_ms)

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            _draw_hand_landmarks(frame, landmarks)
            samples.append(_thumb_index_distance(landmarks))
            status_var.set(f"Sampling hand distance... {elapsed:.1f}s")
        else:
            status_var.set("No hand detected yet")

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        photo = ImageTk.PhotoImage(image=image)
        camera_label.configure(image=photo)
        camera_label.image = photo

        if elapsed >= config.CALIBRATION_DURATION_SECONDS:
            finish()
            return
        root.after(config.CALIBRATION_FRAME_DELAY_MS, update_frame)

    root.baseline = config.PINCH_THRESHOLD
    root.protocol("WM_DELETE_WINDOW", cleanup)
    root.after(config.CALIBRATION_FRAME_DELAY_MS, update_frame)
    root.mainloop()
    return root.baseline


def _show_camera_error() -> None:
    error_root = tk.Tk()
    error_root.withdraw()
    messagebox.showerror("Camera Error", "Camera unavailable, skipping calibration.", parent=error_root)
    error_root.destroy()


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
