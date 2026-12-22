import importlib
import io
import json
import shutil
from datetime import datetime, timezone

import pytest

from src.config import CONFIG_DIR
from src import main as entry

cv2 = pytest.importorskip("cv2")
Detector = importlib.import_module("src.2_object_detection.obj_detect").Detector
Tracker = importlib.import_module("src.3_object_tracking.obj_track").Tracker

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
RUN_ID = "20260102T030405Z"


class StubResult:
    def to_json(self):
        return "[]"


class StubModel:
    """Stands in for ultralytics YOLO: returns at once, no weights needed."""

    def predict(self, image, **kwargs):
        return [StubResult()]


def run_stub(output_root, config_dir=CONFIG_DIR, err=None):
    return entry.run(
        load_model=lambda name: StubModel(),
        gpu_half_supported=False,
        imread=cv2.imread,
        detector_cls=Detector,
        tracker_cls=Tracker,
        config_dir=config_dir,
        output_root=output_root,
        now=NOW,
        install_sigint=False,  # do not change SIGINT handling inside pytest
        err=err or io.StringIO(),
        out=lambda text: None,
    )


def test_stop_run_on_dummy_data_writes_ten_files_and_exits_zero(tmp_path):
    assert run_stub(tmp_path) == 0
    names = sorted(p.name for p in (tmp_path / "output" / RUN_ID).iterdir())
    assert names == [f"{i:06d}.json" for i in range(10)]
    first = json.loads((tmp_path / "output" / RUN_ID / "000000.json").read_text())
    assert first["frame_id"] == 0 and first["model"] == "yolo26n.pt" and first["results"] == []


def test_camera_input_is_refused_at_startup(tmp_path):
    configs = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, configs)
    runtime = json.loads((configs / "runtime.json").read_text())
    runtime["input_source"] = "camera"
    (configs / "runtime.json").write_text(json.dumps(runtime))

    err = io.StringIO()
    assert run_stub(tmp_path, config_dir=configs, err=err) == entry.EXIT_STARTUP_FAILED
    assert "camera input is not implemented" in err.getvalue()
    assert not (tmp_path / "output").exists()


def test_model_load_failure_stops_before_any_frame(tmp_path):
    def broken(name):
        raise OSError("no weights")

    err = io.StringIO()
    code = entry.run(
        load_model=broken,
        gpu_half_supported=False,
        imread=cv2.imread,
        detector_cls=Detector,
        tracker_cls=Tracker,
        output_root=tmp_path,
        now=NOW,
        install_sigint=False,
        err=err,
        out=lambda text: None,
    )
    assert code == entry.EXIT_STARTUP_FAILED
    assert "failed to load" in err.getvalue()
    assert not (tmp_path / "output").exists()
