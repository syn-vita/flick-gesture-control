from unittest.mock import MagicMock


def make_landmark(x, y, z=0.0):
    point = MagicMock()
    point.x = x
    point.y = y
    point.z = z
    return point


def test_build_sample_uses_normalized_label_and_source():
    from capture_gesture_samples import build_sample

    landmarks = [make_landmark(0.5 + (index * 0.01), 0.5 - (index * 0.01), z=index * 0.001) for index in range(21)]
    sample = build_sample("palm", landmarks, source="local")

    assert sample["label"] == "OPEN_PALM"
    assert sample["source"] == "local"
    assert len(sample["landmarks"]) == 21
    assert sample["landmarks"][0] == {"x": 0.5, "y": 0.5, "z": 0.0}
    assert sample["landmarks"][-1] == {"x": 0.7, "y": 0.3, "z": 0.02}


def test_main_releases_capture_if_landmarker_creation_fails(monkeypatch):
    from capture_gesture_samples import main

    class FakeCapture:
        def __init__(self):
            self.released = False

        def release(self):
            self.released = True

    class FakeCv2:
        def destroyAllWindows(self):
            return None

    capture = FakeCapture()

    monkeypatch.setattr("capture_gesture_samples._load_cv2", lambda: FakeCv2())
    monkeypatch.setattr("capture_gesture_samples._load_mediapipe", lambda: object())
    monkeypatch.setattr("capture_gesture_samples._open_capture", lambda cv2_module: capture)
    monkeypatch.setattr("capture_gesture_samples._build_landmarker", lambda mediapipe_module: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr("sys.argv", ["capture_gesture_samples.py"])

    try:
        main()
    except RuntimeError as error:
        assert str(error) == "boom"
    else:
        raise AssertionError("main() should propagate landmarker creation errors")

    assert capture.released is True


def test_main_allows_quit_when_camera_read_fails(monkeypatch):
    from capture_gesture_samples import main

    class FakeCapture:
        def __init__(self):
            self.released = False
            self.read_calls = 0

        def read(self):
            self.read_calls += 1
            return False, None

        def release(self):
            self.released = True

    class FakeLandmarker:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class FakeCv2:
        def __init__(self):
            self.wait_key_calls = 0
            self.destroyed = False

        def waitKey(self, delay_ms):
            self.wait_key_calls += 1
            return ord("q")

        def destroyAllWindows(self):
            self.destroyed = True

    capture = FakeCapture()
    landmarker = FakeLandmarker()
    cv2_module = FakeCv2()

    monkeypatch.setattr("capture_gesture_samples._load_cv2", lambda: cv2_module)
    monkeypatch.setattr("capture_gesture_samples._load_mediapipe", lambda: object())
    monkeypatch.setattr("capture_gesture_samples._open_capture", lambda cv2_module: capture)
    monkeypatch.setattr("capture_gesture_samples._build_landmarker", lambda mediapipe_module: landmarker)
    monkeypatch.setattr("capture_gesture_samples.write_labeled_sample", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not write sample")))
    monkeypatch.setattr("sys.argv", ["capture_gesture_samples.py"])

    main()

    assert capture.read_calls == 1
    assert cv2_module.wait_key_calls == 1
    assert capture.released is True
    assert landmarker.closed is True
    assert cv2_module.destroyed is True


def test_main_sleeps_before_retrying_failed_camera_reads(monkeypatch):
    from capture_gesture_samples import _READ_FAILURE_SLEEP_SECONDS, main

    class FakeCapture:
        def __init__(self):
            self.released = False
            self.read_calls = 0

        def read(self):
            self.read_calls += 1
            return False, None

        def release(self):
            self.released = True

    class FakeLandmarker:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class FakeCv2:
        def __init__(self):
            self.wait_key_calls = 0

        def waitKey(self, delay_ms):
            self.wait_key_calls += 1
            return ord("x") if self.wait_key_calls == 1 else ord("q")

        def destroyAllWindows(self):
            return None

    sleep_calls = []
    capture = FakeCapture()
    landmarker = FakeLandmarker()
    cv2_module = FakeCv2()

    monkeypatch.setattr("capture_gesture_samples._load_cv2", lambda: cv2_module)
    monkeypatch.setattr("capture_gesture_samples._load_mediapipe", lambda: object())
    monkeypatch.setattr("capture_gesture_samples._open_capture", lambda cv2_module: capture)
    monkeypatch.setattr("capture_gesture_samples._build_landmarker", lambda mediapipe_module: landmarker)
    monkeypatch.setattr("capture_gesture_samples.time.sleep", lambda seconds: sleep_calls.append(seconds))
    monkeypatch.setattr("sys.argv", ["capture_gesture_samples.py"])

    main()

    assert capture.read_calls == 2
    assert sleep_calls == [_READ_FAILURE_SLEEP_SECONDS]
    assert capture.released is True
    assert landmarker.closed is True


def test_main_uses_build_sample_before_persisting(monkeypatch):
    from capture_gesture_samples import main

    class FakeCapture:
        def __init__(self):
            self.released = False
            self.read_calls = 0

        def read(self):
            self.read_calls += 1
            if self.read_calls == 1:
                return True, "frame"
            return False, None

        def release(self):
            self.released = True

    class FakeLandmarker:
        def __init__(self):
            self.closed = False

        def detect_for_video(self, mp_image, timestamp_ms):
            return type("Result", (), {"hand_landmarks": [[make_landmark(0.1, 0.2), make_landmark(0.3, 0.4)]]})()

        def close(self):
            self.closed = True

    class FakeCv2:
        COLOR_BGR2RGB = object()

        def __init__(self):
            self.wait_key_calls = 0

        def cvtColor(self, frame, code):
            return "rgb-frame"

        def imshow(self, name, frame):
            return None

        def waitKey(self, delay_ms):
            self.wait_key_calls += 1
            return ord("1") if self.wait_key_calls == 1 else ord("q")

        def destroyAllWindows(self):
            return None

    class FakeMediaPipe:
        class ImageFormat:
            SRGB = "srgb"

        class Image:
            def __init__(self, image_format, data):
                self.image_format = image_format
                self.data = data

    persisted = []
    build_calls = []
    capture = FakeCapture()
    landmarker = FakeLandmarker()
    cv2_module = FakeCv2()

    def fake_build_sample(label, landmarks, source):
        build_calls.append((label, source, len(landmarks)))
        return {
            "label": "UNKNOWN",
            "source": "rebuilt-source",
            "landmarks": [
                {"x": 9.1, "y": 9.2, "z": 9.3},
                {"x": 8.1, "y": 8.2, "z": 8.3},
            ],
        }

    def fake_write_labeled_sample(output_path, label, landmarks, source):
        persisted.append(
            (
                str(output_path),
                label,
                source,
                [(landmark.x, landmark.y, landmark.z) for landmark in landmarks],
            )
        )

    monkeypatch.setattr("capture_gesture_samples._load_cv2", lambda: cv2_module)
    monkeypatch.setattr("capture_gesture_samples._load_mediapipe", lambda: FakeMediaPipe())
    monkeypatch.setattr("capture_gesture_samples._open_capture", lambda cv2_module: capture)
    monkeypatch.setattr("capture_gesture_samples._build_landmarker", lambda mediapipe_module: landmarker)
    monkeypatch.setattr("capture_gesture_samples.build_sample", fake_build_sample)
    monkeypatch.setattr("capture_gesture_samples.write_labeled_sample", fake_write_labeled_sample)
    monkeypatch.setattr("sys.argv", ["capture_gesture_samples.py", "--output", "data/raw/local/test.jsonl"])

    main()

    assert build_calls == [("OPEN_PALM", "local", 2)]
    assert persisted == [
        (
            "data\\raw\\local\\test.jsonl",
            "UNKNOWN",
            "rebuilt-source",
            [(9.1, 9.2, 9.3), (8.1, 8.2, 8.3)],
        )
    ]
