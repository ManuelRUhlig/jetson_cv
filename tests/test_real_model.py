"""Optional smoke test with the real YOLO model. Deselected by default (see pytest.ini).

Run it with:  .venv/bin/python -m pytest -m real_model -q
Needs ultralytics, torch, cv2 and yolo26n.pt in the project root; skips otherwise.
"""

import importlib
import json

import pytest

from src.config import PROJECT_ROOT, load_dummy_capture_config, load_detector_config

pytestmark = pytest.mark.real_model


def test_real_yolo_detects_on_one_dummy_frame():
    pytest.importorskip("ultralytics")
    torch = pytest.importorskip("torch")
    cv2 = pytest.importorskip("cv2")
    weights = PROJECT_ROOT / "yolo26n.pt"
    if not weights.exists():
        pytest.skip(f"weights not found: {weights}")

    from ultralytics import YOLO

    capture = importlib.import_module("src.0_import.dummy_capture").DummyCapture(
        load_dummy_capture_config(), cv2.imread
    )
    detector = importlib.import_module("src.2_object_detection.obj_detect").Detector(
        load_detector_config(), YOLO, torch.cuda.is_available()
    )
    frame = capture.read()
    detections = detector.detect(frame)

    assert detections.frame_id == 0 and detections.image_side == "right"
    # Results.to_json() is a JSON list; an empty list is a valid answer for this frame.
    assert isinstance(json.loads(detections.model_result.to_json()), list)
