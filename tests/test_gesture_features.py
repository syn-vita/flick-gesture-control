import numpy as np
import pytest
from types import SimpleNamespace


def make_landmark(x, y, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def test_extract_features_returns_stable_vector_shape():
    from gesture_features import FEATURE_VERSION, extract_features

    landmarks = [
        make_landmark(0.50, 0.90),
        make_landmark(0.46, 0.82),
        make_landmark(0.43, 0.74),
        make_landmark(0.40, 0.66),
        make_landmark(0.37, 0.60),
        make_landmark(0.56, 0.68),
        make_landmark(0.60, 0.54),
        make_landmark(0.64, 0.40),
        make_landmark(0.68, 0.26),
        make_landmark(0.50, 0.66),
        make_landmark(0.50, 0.50),
        make_landmark(0.50, 0.34),
        make_landmark(0.50, 0.18),
        make_landmark(0.44, 0.68),
        make_landmark(0.40, 0.54),
        make_landmark(0.36, 0.40),
        make_landmark(0.32, 0.26),
        make_landmark(0.38, 0.72),
        make_landmark(0.34, 0.60),
        make_landmark(0.30, 0.48),
        make_landmark(0.26, 0.36),
    ]

    features = extract_features(landmarks)

    assert FEATURE_VERSION == 1
    assert isinstance(features, np.ndarray)
    assert features.ndim == 1
    assert features.shape == (74,)


def test_extract_features_is_translation_invariant():
    from gesture_features import extract_features

    base = [
        make_landmark(0.50, 0.90),
        make_landmark(0.46, 0.82),
        make_landmark(0.43, 0.74),
        make_landmark(0.40, 0.66),
        make_landmark(0.37, 0.60),
        make_landmark(0.56, 0.68),
        make_landmark(0.60, 0.54),
        make_landmark(0.64, 0.40),
        make_landmark(0.68, 0.26),
        make_landmark(0.50, 0.66),
        make_landmark(0.50, 0.50),
        make_landmark(0.50, 0.34),
        make_landmark(0.50, 0.18),
        make_landmark(0.44, 0.68),
        make_landmark(0.40, 0.54),
        make_landmark(0.36, 0.40),
        make_landmark(0.32, 0.26),
        make_landmark(0.38, 0.72),
        make_landmark(0.34, 0.60),
        make_landmark(0.30, 0.48),
        make_landmark(0.26, 0.36),
    ]
    shifted = [make_landmark(point.x + 0.10, point.y - 0.08) for point in base]

    base_features = extract_features(base)
    shifted_features = extract_features(shifted)

    np.testing.assert_allclose(base_features, shifted_features, atol=1e-6)


def test_extract_features_rejects_invalid_landmarks():
    from gesture_features import extract_features

    with pytest.raises(ValueError, match="21 landmarks"):
        extract_features([make_landmark(0.5, 0.5) for _ in range(20)])

    invalid = [make_landmark(0.5, 0.5) for _ in range(21)]
    del invalid[3].y

    with pytest.raises(ValueError, match="x and y attributes"):
        extract_features(invalid)
