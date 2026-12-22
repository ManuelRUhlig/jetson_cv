import dataclasses

import pytest

from src.data_types import Detections, Frame, Tracks


def test_fields_match_spec():
    names = lambda cls: [f.name for f in dataclasses.fields(cls)]
    assert names(Frame) == [
        "frame_id", "capture_timestamp", "series_id", "frame_suffix",
        "image_left", "image_right", "ingest_time",
    ]
    assert names(Detections) == [
        "frame_id", "capture_timestamp", "series_id", "frame_suffix", "ingest_time",
        "image_side", "model", "model_result",
    ]
    assert names(Tracks) == [
        "frame_id", "capture_timestamp", "series_id", "frame_suffix", "ingest_time",
        "detections",
    ]


def test_ingest_time_is_required():
    with pytest.raises(TypeError):
        Frame(0, 0.0, "000000", "10", None, None)


def test_tracks_forward_detections_and_result_object_unchanged():
    result = object()  # stands in for an ultralytics Results object
    det = Detections(0, 0.0, "000000", "10", 1.0, "right", "yolo26n.pt", result)
    tracks = Tracks(0, 0.0, "000000", "10", 1.0, det)
    assert tracks.detections is det
    assert tracks.detections.model_result is result
