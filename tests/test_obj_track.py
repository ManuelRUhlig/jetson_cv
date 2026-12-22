import pytest

from src.config import load_tracker_config
from src.data_types import Detections

from src.stages.obj_track import Tracker


def test_config_has_only_the_wait():
    assert load_tracker_config() == {"wait_ms": 100}


def test_update_forwards_detections_unchanged():
    result = object()
    det = Detections(3, 1.5, "000001", "11", 9.0, "left", "yolo26n.pt", result)
    tracks = Tracker(dict(load_tracker_config(), wait_ms=0)).update(det)

    assert tracks.detections is det
    assert tracks.detections.model_result is result
    assert (tracks.frame_id, tracks.capture_timestamp, tracks.series_id,
            tracks.frame_suffix, tracks.ingest_time) == (3, 1.5, "000001", "11", 9.0)


def det_for(i):
    return Detections(i, i * 0.5, "000000", "10", 1.0, "right", "yolo26n.pt", object())


@pytest.mark.parametrize("wait_ms, expected", [(100, [0.1, 0.1]), (0, [])])
def test_configured_wait_sleeps_once_per_frame(monkeypatch, wait_ms, expected):
    from src.stages import obj_track

    calls = []
    monkeypatch.setattr(obj_track.time, "sleep", calls.append)
    tracker = Tracker(dict(load_tracker_config(), wait_ms=wait_ms))
    tracker.update(det_for(0))
    tracker.update(det_for(1))
    assert calls == expected
