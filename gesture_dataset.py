from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import config

LABEL_ALIASES = {
    "PALM": "OPEN_PALM",
    "FIST": "CLOSED_FIST",
    "THUMB_UP": "THUMBS_UP",
    "PINCH": "PINCH",
    "NO_GESTURE": "UNKNOWN",
}


def normalize_label(label: str) -> str:
    normalized = LABEL_ALIASES.get(label.upper(), label.upper())
    if normalized not in config.GESTURE_LABELS:
        raise ValueError(f"Unsupported label: {label}")
    return normalized


def serialize_landmarks(landmarks) -> list[dict[str, float]]:
    return [{"x": point.x, "y": point.y, "z": getattr(point, "z", 0.0)} for point in landmarks]


def write_labeled_sample(output_path: Path, label: str, landmarks, source: str) -> None:
    payload = {
        "label": normalize_label(label),
        "source": source,
        "landmarks": serialize_landmarks(landmarks),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def load_labeled_samples(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Labeled sample file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                row["label"] = normalize_label(row["label"])
                rows.append(row)
    return rows
