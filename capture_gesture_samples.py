from __future__ import annotations

import argparse
import time
from pathlib import Path

import config
from gesture_dataset import normalize_label, serialize_landmarks, write_labeled_sample

LABEL_KEYS = {
    ord("1"): "OPEN_PALM",
    ord("2"): "CLOSED_FIST",
    ord("3"): "THUMBS_UP",
    ord("4"): "PINCH",
    ord("0"): "UNKNOWN",
}

_READ_FAILURE_SLEEP_SECONDS = 0.05


def build_sample(label: str, landmarks, source: str) -> dict:
    return {
        "label": normalize_label(label),
        "source": source,
        "landmarks": serialize_landmarks(landmarks),
    }


def _sample_landmarks_to_objects(sample_landmarks):
    return [type("Landmark", (), point) for point in sample_landmarks]


def _load_cv2():
    import cv2

    return cv2


def _load_mediapipe():
    import mediapipe as mp

    return mp


def _open_capture(cv2_module):
    capture = cv2_module.VideoCapture(config.CAMERA_INDEX)
    if not capture.isOpened():
        raise RuntimeError("Cannot open capture device")

    capture.set(cv2_module.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    capture.set(cv2_module.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    return capture


def _build_landmarker(mediapipe_module):
    options = mediapipe_module.tasks.vision.HandLandmarkerOptions(
        base_options=mediapipe_module.tasks.BaseOptions(model_asset_path=config.HAND_LANDMARKER_MODEL_PATH),
        running_mode=mediapipe_module.tasks.vision.RunningMode.VIDEO,
        num_hands=config.DETECTOR_MAX_HANDS,
        min_hand_detection_confidence=config.DETECTOR_MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=config.DETECTOR_MIN_TRACKING_CONFIDENCE,
        min_tracking_confidence=config.DETECTOR_MIN_TRACKING_CONFIDENCE,
    )
    return mediapipe_module.tasks.vision.HandLandmarker.create_from_options(options)


def _wait_for_key(cv2_module) -> int:
    return cv2_module.waitKey(config.DETECTOR_FRAME_DELAY_MS) & 0xFF


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw/local/samples.jsonl")
    args = parser.parse_args()

    cv2_module = _load_cv2()
    mediapipe_module = _load_mediapipe()

    capture = None
    landmarker = None
    output_path = Path(args.output)

    try:
        capture = _open_capture(cv2_module)
        landmarker = _build_landmarker(mediapipe_module)

        while True:
            ok, frame = capture.read()
            if not ok:
                key = _wait_for_key(cv2_module)
                if key in (ord("q"), ord("Q")):
                    break
                time.sleep(_READ_FAILURE_SLEEP_SECONDS)
                continue

            frame_rgb = cv2_module.cvtColor(frame, cv2_module.COLOR_BGR2RGB)
            mp_image = mediapipe_module.Image(
                image_format=mediapipe_module.ImageFormat.SRGB,
                data=frame_rgb,
            )
            timestamp_ms = int(time.time() * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            cv2_module.imshow("Capture Gesture Samples", frame)
            key = _wait_for_key(cv2_module)
            if key in (ord("q"), ord("Q")):
                break

            label = LABEL_KEYS.get(key)
            if label is None or not result.hand_landmarks:
                continue

            landmarks = result.hand_landmarks[0]
            sample = build_sample(label, landmarks, source="local")
            write_labeled_sample(
                output_path,
                sample["label"],
                _sample_landmarks_to_objects(sample["landmarks"]),
                source=sample["source"],
            )
    finally:
        if capture is not None:
            capture.release()
        cv2_module.destroyAllWindows()
        if landmarker is not None:
            landmarker.close()


if __name__ == "__main__":
    main()
