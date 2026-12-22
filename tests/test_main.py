import io
import json
import shutil
from datetime import datetime, timezone

import pytest

from src.config import CONFIG_DIR
from src import main as entry
from tests.stubs import StubModel

cv2 = pytest.importorskip("cv2")
from src.stages.obj_detect import Detector
from src.stages.obj_track import Tracker

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
RUN_ID = "20260102T030405Z"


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


def configs_with(tmp_path, **runtime_overrides):
    """Copy of configs/ with runtime.json keys overridden."""
    configs = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, configs)
    runtime = json.loads((configs / "runtime.json").read_text())
    runtime.update(runtime_overrides)
    (configs / "runtime.json").write_text(json.dumps(runtime))
    return configs


STAGE_CONFIGS = ("dummy_capture", "preprocessing", "obj_detect", "obj_track")


def set_stage_waits(configs, wait_ms):
    """Set wait_ms in every stage config of a configs/ copy (runtime.json has none)."""
    for name in STAGE_CONFIGS:
        path = configs / f"{name}.json"
        cfg = json.loads(path.read_text())
        cfg["wait_ms"] = wait_ms
        path.write_text(json.dumps(cfg))


def test_stop_run_on_dummy_data_writes_ten_files_and_exits_zero(tmp_path):
    # Exact count with the stub. Annotation is off here: PNG encoding slows the sink, and
    # drop-oldest could then drop a frame. Annotated output is covered in test_output.py.
    configs = configs_with(tmp_path / "cfg", save_annotated_images=False)
    set_stage_waits(configs, 0)  # the stage waits would make drop-oldest drop frames
    assert run_stub(tmp_path, config_dir=configs) == 0
    run_dir = tmp_path / "output" / RUN_ID
    assert sorted(p.name for p in run_dir.glob("*.json")) == [f"{i:06d}.json" for i in range(10)]
    assert not list(run_dir.glob("*.png"))
    first = json.loads((run_dir / "000000.json").read_text())
    assert first["frame_id"] == 0 and first["model"] == "yolo26n.pt" and first["results"] == []


def test_default_run_writes_a_png_next_to_each_json(tmp_path):
    configs = configs_with(tmp_path / "cfg")  # save_annotated_images defaults to true
    set_stage_waits(configs, 0)  # keeps the run fast; the waits are covered per stage
    assert run_stub(tmp_path, config_dir=configs) == 0
    run_dir = tmp_path / "output" / RUN_ID
    jsons = sorted(p.stem for p in run_dir.glob("*.json"))
    assert jsons and sorted(p.stem for p in run_dir.glob("*.png")) == jsons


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
