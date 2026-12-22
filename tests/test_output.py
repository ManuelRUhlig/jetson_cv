import json
from datetime import datetime, timezone

import numpy as np
import pytest

from src.config import (
    PROJECT_ROOT,
    load_detector_config,
    load_dummy_capture_config,
    load_preprocessing_config,
    load_tracker_config,
)
from src.data_types import Detections, Tracks
from src.runtime.output import JsonWriter, annotate
from src.runtime.pipeline import Pipeline
from tests.stubs import FakeBoxes, StubModel, StubResult

cv2 = pytest.importorskip("cv2")
from src.stages.capture import DummyCapture
from src.stages.preprocessing import Preprocessor
from src.stages.obj_detect import Detector
from src.stages.obj_track import Tracker

JOIN_TIMEOUT = 30
NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
RUN_ID = "20260102T030405Z"
CAR_JSON = json.dumps([{"name": "car", "confidence": 0.9}])


def stub_pipeline(writer):
    capture = DummyCapture(dict(load_dummy_capture_config(), wait_ms=0), cv2.imread)
    detector = Detector(dict(load_detector_config(), wait_ms=0), lambda name: StubModel(result_json=CAR_JSON), False)
    return Pipeline(
        source=("capture", capture.read),
        stages=[
            ("preprocess", Preprocessor(dict(load_preprocessing_config(), wait_ms=0)).process),
            ("detect", detector.detect),
            ("track", Tracker(dict(load_tracker_config(), wait_ms=0)).update),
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
    capture = DummyCapture(dict(load_dummy_capture_config(), wait_ms=0), cv2.imread)
    detector = Detector(dict(load_detector_config(), wait_ms=0), lambda name: StubModel(), False)

    def detect_nothing(frame):
        d = detector.detect(frame)
        d.model_result = NoDetections()
        return d

    pipeline = Pipeline(
        source=("capture", capture.read),
        stages=[
            ("detect", detect_nothing),
            ("track", Tracker(dict(load_tracker_config(), wait_ms=0)).update),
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


GREEN = np.array([0, 255, 0], dtype=np.uint8)  # BOX_COLOR, BGR
TWO_BOXES = FakeBoxes(xyxy=[[10, 20, 100, 120], [200, 50, 300, 150]], conf=[0.91234, 0.5], cls=[0, 1])
NAMES = {0: "car", 1: "person"}


def test_annotate_counts_boxes_and_draws_on_a_copy():
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    canvas, drawn = annotate(image, StubResult(orig_img=image, boxes=TWO_BOXES, names=NAMES))
    assert drawn == 2
    assert np.array_equal(canvas[20, 10], GREEN)  # top-left corner of the first box
    assert not image.any()  # the input image itself is not modified


def test_annotated_png_per_frame_has_boxes_and_input_size(tmp_path):
    # Driven synchronously (no threads) so the 10-PNG count is exact regardless of timing.
    right_path = PROJECT_ROOT / "data/dummy_data/image_3_right/000000_10.png"
    writer = JsonWriter("output", now=NOW, root=tmp_path, save_annotated=True)
    model = StubModel(boxes=TWO_BOXES, names=NAMES)
    capture = DummyCapture(dict(load_dummy_capture_config(), wait_ms=0), cv2.imread)
    detector = Detector(dict(load_detector_config(), wait_ms=0), lambda name: model, False)
    tracker = Tracker(dict(load_tracker_config(), wait_ms=0))
    frames = []
    while (frame := capture.read()) is not None:
        frames.append(frame)
    for frame in frames:
        writer.write(tracker.update(detector.detect(frame)))

    pngs = sorted(p.name for p in writer.run_dir.glob("*.png"))
    assert pngs == [f"{i:06d}.png" for i in range(10)]
    saved = cv2.imread(str(writer.run_dir / "000000.png"))
    assert saved.shape == cv2.imread(str(right_path)).shape  # same size as the input image
    assert np.array_equal(saved[20, 10], GREEN)  # first box drawn
    # Two boxes drawn on each frame: the detector's boxes are the same on every frame.
    assert annotate(frames[0].image_right, model.results[3])[1] == 2


def test_frame_without_detections_still_gets_a_plain_png(tmp_path):
    image = np.full((50, 80, 3), 7, dtype=np.uint8)
    writer = JsonWriter("output", now=NOW, root=tmp_path, save_annotated=True)
    det = Detections(0, 0.0, "000000", "10", 1.0, "right", "yolo26n.pt",
                     StubResult(orig_img=image))
    writer.write(Tracks(0, 0.0, "000000", "10", 1.0, det))

    saved = cv2.imread(str(writer.run_dir / "000000.png"))
    assert np.array_equal(saved, image)  # no boxes: the image comes out unchanged


def test_annotated_png_is_never_overwritten(tmp_path):
    image = np.zeros((50, 80, 3), dtype=np.uint8)
    writer = JsonWriter("output", now=NOW, root=tmp_path, save_annotated=True)
    (writer.run_dir / "000000.png").write_bytes(b"earlier run")
    det = Detections(0, 0.0, "000000", "10", 1.0, "right", "yolo26n.pt",
                     StubResult(orig_img=image))
    with pytest.raises(FileExistsError):
        writer.write(Tracks(0, 0.0, "000000", "10", 1.0, det))
    assert (writer.run_dir / "000000.png").read_bytes() == b"earlier run"


def test_no_png_when_annotation_is_off(tmp_path):
    image = np.zeros((50, 80, 3), dtype=np.uint8)
    writer = JsonWriter("output", now=NOW, root=tmp_path)  # save_annotated defaults to False
    det = Detections(0, 0.0, "000000", "10", 1.0, "right", "yolo26n.pt",
                     StubResult(orig_img=image))
    writer.write(Tracks(0, 0.0, "000000", "10", 1.0, det))
    assert [p.name for p in writer.run_dir.iterdir()] == ["000000.json"]
