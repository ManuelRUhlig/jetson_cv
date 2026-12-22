import importlib
import json
from datetime import datetime, timezone

import pytest

from src.config import (
    load_detector_config,
    load_dummy_capture_config,
    load_preprocessing_config,
    load_tracker_config,
)
from src.runtime.output import JsonWriter
from src.runtime.pipeline import Pipeline

cv2 = pytest.importorskip("cv2")
DummyCapture = importlib.import_module("src.0_import.dummy_capture").DummyCapture
Preprocessor = importlib.import_module("src.1_preprocessing.preprocessing").Preprocessor
Detector = importlib.import_module("src.2_object_detection.obj_detect").Detector
Tracker = importlib.import_module("src.3_object_tracking.obj_track").Tracker

JOIN_TIMEOUT = 30
NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
RUN_ID = "20260102T030405Z"


class StubResult:
    """Stands in for ultralytics Results: one fixed detection, serialized like Results.to_json()."""

    def to_json(self):
        return json.dumps([{"name": "car", "confidence": 0.9}])


class StubModel:
    def predict(self, image, **kwargs):
        return [StubResult()]


def stub_pipeline(writer):
    capture = DummyCapture(load_dummy_capture_config(), cv2.imread)
    detector = Detector(load_detector_config(), lambda name: StubModel(), False)
    return Pipeline(
        source=("capture", capture.read),
        stages=[
            ("preprocess", Preprocessor(load_preprocessing_config()).process),
            ("detect", detector.detect),
            ("track", Tracker(load_tracker_config()).update),
            ("sink", writer.write),
        ],
        queue_size=2,
        close_source=capture.close,
    )


def test_stub_run_writes_exactly_ten_files(tmp_path):
    writer = JsonWriter("output", now=NOW, root=tmp_path)
    pipeline = stub_pipeline(writer)
    pipeline.start()
    pipeline.join(JOIN_TIMEOUT)

    files = sorted(p.name for p in writer.run_dir.iterdir())
    assert files == [f"{i:06d}.json" for i in range(10)]
    assert writer.run_dir == tmp_path / "output" / RUN_ID


def test_file_content_matches_spec(tmp_path):
    writer = JsonWriter("output", now=NOW, root=tmp_path)
    pipeline = stub_pipeline(writer)
    pipeline.start()
    pipeline.join(JOIN_TIMEOUT)

    data = json.loads((writer.run_dir / "000001.json").read_text())
    assert data == {
        "frame_id": 1,
        "series_id": "000000",
        "frame_suffix": "11",
        "capture_timestamp": 0.5,
        "image_side": "right",
        "model": "yolo26n.pt",
        "results": [{"name": "car", "confidence": 0.9}],
    }


def test_empty_detection_writes_empty_results(tmp_path):
    class NoDetections:
        def to_json(self):
            return "[]"

    writer = JsonWriter("output", now=NOW, root=tmp_path)
    capture = DummyCapture(load_dummy_capture_config(), cv2.imread)
    detector = Detector(load_detector_config(), lambda name: StubModel(), False)

    def detect_nothing(frame):
        d = detector.detect(frame)
        d.model_result = NoDetections()
        return d

    pipeline = Pipeline(
        source=("capture", capture.read),
        stages=[
            ("detect", detect_nothing),
            ("track", Tracker(load_tracker_config()).update),
            ("sink", writer.write),
        ],
        queue_size=2,
        close_source=capture.close,
    )
    pipeline.start()
    pipeline.join(JOIN_TIMEOUT)
    assert json.loads((writer.run_dir / "000000.json").read_text())["results"] == []


def test_repeated_run_id_never_overwrites(tmp_path):
    first = JsonWriter("output", now=NOW, root=tmp_path)
    (first.run_dir / "000000.json").write_text("earlier run")

    second = JsonWriter("output", now=NOW, root=tmp_path)  # same run_id, same folder
    pipeline = stub_pipeline(second)
    pipeline.start()
    with pytest.raises(RuntimeError, match="'sink' failed"):
        pipeline.join(JOIN_TIMEOUT)
    assert not any(w.thread.is_alive() for w in pipeline.workers)
    assert (first.run_dir / "000000.json").read_text() == "earlier run"


def test_unwritable_output_fails_at_startup(tmp_path):
    blocker = tmp_path / "output"
    blocker.write_text("a file, not a folder")
    with pytest.raises(OSError):
        JsonWriter("output", now=NOW, root=tmp_path)
