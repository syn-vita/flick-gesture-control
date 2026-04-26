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


def run_calibration() -> float:
    """
    Open a calibration window, sample thumb-index distance, and return
    the average baseline distance for later pinch normalization.
    """
    capture = cv2.VideoCapture(config.CAMERA_INDEX)
    if not capture.isOpened():
        _show_camera_error()
        return config.PINCH_THRESHOLD

    mp_hands = mp.solutions.hands
    drawing_utils = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=config.CALIBRATION_MAX_HANDS,
        min_detection_confidence=config.CALIBRATION_MIN_DETECTION_CONFIDENCE,
    )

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
        hands.close()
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
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            drawing_utils.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            samples.append(_thumb_index_distance(hand_landmarks.landmark, mp_hands))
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


def _thumb_index_distance(landmarks, mp_hands) -> float:
    thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
    index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    delta_x = thumb_tip.x - index_tip.x
    delta_y = thumb_tip.y - index_tip.y
    return math.hypot(delta_x, delta_y)
