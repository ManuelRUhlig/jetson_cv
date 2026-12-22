import importlib

from src.config import load_tracker_config
from src.data_types import Detections

Tracker = importlib.import_module("src.3_object_tracking.obj_track").Tracker


def test_config_is_empty_placeholder():
    assert load_tracker_config() == {}


def test_update_forwards_detections_unchanged():
    result = object()
    det = Detections(3, 1.5, "000001", "11", 9.0, "left", "yolo26n.pt", result)
    tracks = Tracker(load_tracker_config()).update(det)

    assert tracks.detections is det
    assert tracks.detections.model_result is result
    assert (tracks.frame_id, tracks.capture_timestamp, tracks.series_id,
            tracks.frame_suffix, tracks.ingest_time) == (3, 1.5, "000001", "11", 9.0)
