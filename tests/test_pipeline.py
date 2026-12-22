import importlib
import time

import pytest

from src.config import (
    load_detector_config,
    load_dummy_capture_config,
    load_preprocessing_config,
    load_tracker_config,
)
from src.data_types import Tracks
from src.runtime.pipeline import Pipeline
from src.runtime.queues import dropped_count

cv2 = pytest.importorskip("cv2")
DummyCapture = importlib.import_module("src.0_import.dummy_capture").DummyCapture
Preprocessor = importlib.import_module("src.1_preprocessing.preprocessing").Preprocessor
Detector = importlib.import_module("src.2_object_detection.obj_detect").Detector
Tracker = importlib.import_module("src.3_object_tracking.obj_track").Tracker

JOIN_TIMEOUT = 30


class StubResult:
    pass


class StubModel:
    """Returns at once: no real YOLO."""

    def predict(self, image, **kwargs):
        return [StubResult()]


def all_dead(pipeline):
    return not any(w.thread.is_alive() for w in pipeline.workers)


def test_stop_mode_runs_end_to_end_on_dummy_data():
    before = dropped_count()
    capture = DummyCapture(load_dummy_capture_config(), cv2.imread)
    detector = Detector(load_detector_config(), lambda name: StubModel(), False)
    preprocessor = Preprocessor(load_preprocessing_config())
    tracker = Tracker(load_tracker_config())
    results = []
    pipeline = Pipeline(
        source=("capture", capture.read),
        stages=[
            ("preprocess", preprocessor.process),
            ("detect", detector.detect),
            ("track", tracker.update),
            ("sink", results.append),
        ],
        queue_size=2,
    )
    pipeline.start()
    pipeline.join(JOIN_TIMEOUT)

    assert all_dead(pipeline)
    # Every frame is either delivered or dropped by a full queue (accounted for, not lost).
    assert len(results) + (dropped_count() - before) == 10
    ids = [t.frame_id for t in results]
    assert ids == sorted(set(ids))
    assert all(isinstance(t, Tracks) for t in results)
    assert all(t.detections.model_result is not None for t in results)
    assert len(pipeline.workers[0].times) == 11  # 10 frames + the final None
    assert all(t >= 0 for t in pipeline.workers[2].times)


def test_empty_source_ends_cleanly():
    pipeline = Pipeline(("capture", lambda: None), [("sink", lambda x: None)], queue_size=1)
    pipeline.start()
    pipeline.join(5)
    assert all_dead(pipeline)


def test_loop_mode_stops_on_stop_event_and_all_threads_exit():
    capture = DummyCapture(dict(load_dummy_capture_config(), end_behavior="loop"), cv2.imread)
    results = []
    pipeline = Pipeline(
        source=("capture", capture.read),
        stages=[("sink", results.append)],
        queue_size=2,
    )
    pipeline.start()
    deadline = time.monotonic() + JOIN_TIMEOUT
    while len(results) < 25 and time.monotonic() < deadline:
        time.sleep(0.01)
    pipeline.stop(timeout=JOIN_TIMEOUT)  # raises if any thread is still alive

    assert all_dead(pipeline)
    assert len(results) >= 25
    assert [f.frame_id for f in results[:25]] == list(range(25))


def test_stage_failure_stops_the_pipeline():
    def boom(frame):
        # Fails on its first item: drop-oldest can thin the stream, but the newest item always gets through.
        raise ValueError("stage broke")

    numbers = iter(range(1000))
    pipeline = Pipeline(
        source=("capture", lambda: next(numbers, None)),
        stages=[("boom", boom), ("sink", lambda x: None)],
        queue_size=2,
    )
    pipeline.start()
    with pytest.raises(RuntimeError, match="'boom' failed: stage broke"):
        pipeline.join(JOIN_TIMEOUT)
    assert all_dead(pipeline)
