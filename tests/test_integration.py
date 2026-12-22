"""Integration: the full pipeline (capture, preprocess, detect, track, sink) with the stub detector."""

import importlib
import time

import pytest

from src.config import (
    load_detector_config,
    load_dummy_capture_config,
    load_preprocessing_config,
    load_tracker_config,
)
from src.runtime.pipeline import Pipeline
from tests.stubs import StubModel

cv2 = pytest.importorskip("cv2")
DummyCapture = importlib.import_module("src.0_import.dummy_capture").DummyCapture
Preprocessor = importlib.import_module("src.1_preprocessing.preprocessing").Preprocessor
Detector = importlib.import_module("src.2_object_detection.obj_detect").Detector
Tracker = importlib.import_module("src.3_object_tracking.obj_track").Tracker

JOIN_TIMEOUT = 30


def test_loop_mode_full_pipeline_with_stub_runs_until_stop_event():
    capture = DummyCapture(dict(load_dummy_capture_config(), end_behavior="loop"), cv2.imread)
    detector = Detector(load_detector_config(), lambda name: StubModel(), False)
    results = []
    pipeline = Pipeline(
        source=("capture", capture.read),
        stages=[
            ("preprocess", Preprocessor(load_preprocessing_config()).process),
            ("detect", detector.detect),
            ("track", Tracker(load_tracker_config()).update),
            ("sink", results.append),
        ],
        queue_size=2,
        close_source=capture.close,
    )
    pipeline.start()

    # Runs until stopped: wait until frames past the 10 in the dataset have arrived.
    deadline = time.monotonic() + JOIN_TIMEOUT
    while len(results) < 25 and time.monotonic() < deadline:
        time.sleep(0.01)
    pipeline.stop(timeout=JOIN_TIMEOUT)  # ends via the stop event; raises if a thread hangs

    assert not any(w.thread.is_alive() for w in pipeline.workers)
    ids = [t.frame_id for t in results]
    assert ids == sorted(set(ids))  # never repeats or goes backwards
    assert max(ids) >= 10  # keeps increasing past the 10 frames of the dataset
    assert all(t.capture_timestamp == 0.5 * t.frame_id for t in results)
