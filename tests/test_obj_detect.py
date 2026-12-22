import logging

import numpy as np
import pytest

from src.config import load_detector_config
from src.data_types import Frame
from tests.stubs import StubModel

from src.stages.obj_detect import Detector


def cfg(**overrides):
    return dict(load_detector_config(), **{"wait_ms": 0, **overrides})  # no per-frame wait unless asked


def make_frame(i):
    return Frame(i, i * 0.5, "000000", "10", f"L{i}", f"R{i}", 1.0)


def test_inference_only_on_selected_side(tmp_path):
    for side in ["left", "right"]:
        model = StubModel()
        det = Detector(cfg(image_side=side, warmup_iterations=3), lambda name: model, False, root=tmp_path)
        frames = [make_frame(i) for i in range(10)]
        dets = [det.detect(f) for f in frames]

        inference = model.calls[3:]  # first 3 calls are warmup
        assert len(inference) == 10
        for (image, _), frame in zip(inference, frames):
            assert image == (frame.image_left if side == "left" else frame.image_right)
        assert all(d.image_side == side for d in dets)


def test_warmup_runs_configured_times_on_blank_image(tmp_path):
    model = StubModel()
    Detector(cfg(warmup_iterations=2), lambda name: model, False, root=tmp_path)
    assert len(model.calls) == 2
    assert all(image.shape == (640, 640, 3) and not image.any() for image, _ in model.calls)


def test_model_result_is_unmodified(tmp_path):
    model = StubModel()
    det = Detector(cfg(warmup_iterations=0), lambda name: model, False, root=tmp_path)
    d = det.detect(make_frame(4))
    assert d.model_result is model.results[0]
    assert (d.frame_id, d.capture_timestamp, d.series_id, d.frame_suffix, d.ingest_time, d.model) == (
        4, 2.0, "000000", "10", 1.0, "yolo26n.pt",
    )


def test_half_passed_only_when_gpu_supports_it(tmp_path, caplog):
    model = StubModel()
    with caplog.at_level(logging.WARNING):
        Detector(cfg(half=True, warmup_iterations=1), lambda name: model, True, root=tmp_path)
    assert model.calls[-1][1]["half"] is True
    assert not caplog.records

    model = StubModel()
    with caplog.at_level(logging.WARNING):
        Detector(cfg(half=True, warmup_iterations=1), lambda name: model, False, root=tmp_path)
    assert model.calls[-1][1]["half"] is False
    assert len([r for r in caplog.records if "half precision" in r.getMessage()]) == 1


def test_load_failure_names_model(tmp_path):
    def broken(name):
        raise OSError("no such file")

    with pytest.raises(RuntimeError, match="'yolo26n.pt' failed to load"):
        Detector(cfg(), broken, False, root=tmp_path)


def test_warmup_failure_fails_before_capture(tmp_path):
    with pytest.raises(RuntimeError, match="'yolo26n.pt' failed to warm up"):
        Detector(cfg(warmup_iterations=1), lambda name: StubModel(fail=True), False, root=tmp_path)


@pytest.mark.parametrize("wait_ms, expected", [(100, [0.1, 0.1]), (0, [])])
def test_configured_wait_sleeps_once_per_frame_not_in_warmup(tmp_path, monkeypatch, wait_ms, expected):
    from src.stages import obj_detect

    calls = []
    monkeypatch.setattr(obj_detect.time, "sleep", calls.append)
    det = Detector(cfg(wait_ms=wait_ms, warmup_iterations=3), lambda name: StubModel(), False, root=tmp_path)
    assert calls == []  # warmup does not wait
    det.detect(make_frame(0))
    det.detect(make_frame(1))
    assert calls == expected
