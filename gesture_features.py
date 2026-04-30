from __future__ import annotations

import numpy as np

WRIST = 0
MIDDLE_MCP = 9
FINGERTIPS = (4, 8, 12, 16, 20)
FINGER_PIPS = (3, 6, 10, 14, 18)

FEATURE_VERSION = 1


def _coords(landmarks) -> np.ndarray:
    if len(landmarks) != 21:
        raise ValueError("extract_features requires exactly 21 landmarks")

    rows = []
    for point in landmarks:
        if not hasattr(point, "x") or not hasattr(point, "y"):
            raise ValueError("each landmark must provide x and y attributes")
        rows.append([point.x, point.y, getattr(point, "z", 0.0)])

    return np.array(rows, dtype=float)


def _hand_scale(coords: np.ndarray) -> float:
    wrist = coords[WRIST]
    middle_mcp = coords[MIDDLE_MCP]
    scale = np.linalg.norm(middle_mcp[:2] - wrist[:2])
    return max(scale, 1e-6)


def extract_features(landmarks) -> np.ndarray:
    coords = _coords(landmarks)
    centered = coords - coords[WRIST]
    normalized = centered / _hand_scale(coords)

    fingertip_distances = [np.linalg.norm(normalized[tip][:2]) for tip in FINGERTIPS]
    finger_curl = [
        np.linalg.norm(normalized[tip][:2] - normalized[pip][:2]) for tip, pip in zip(FINGERTIPS, FINGER_PIPS)
    ]
    pinch_distance = np.linalg.norm(normalized[4][:2] - normalized[8][:2])

    return np.concatenate(
        [
            normalized.reshape(-1),
            np.array(fingertip_distances, dtype=float),
            np.array(finger_curl, dtype=float),
            np.array([pinch_distance], dtype=float),
        ]
    )
