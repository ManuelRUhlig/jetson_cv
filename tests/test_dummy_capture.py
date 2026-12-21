import importlib

from src.config import load_dummy_capture_config, PROJECT_ROOT

capture_mod = importlib.import_module("src.0_import.dummy_capture")
DummyCapture = capture_mod.DummyCapture


def fake_imread(calls):
    def imread(path):
        calls.append(path)
        return ("img", path)  # any non-None value stands in for a decoded image
    return imread


def read_all(cap):
    frames = []
    while (f := cap.read()) is not None:
        frames.append(f)
    return frames


def test_order_and_default_timestamps():
    calls = []
    cfg = load_dummy_capture_config()
    frames = read_all(DummyCapture(cfg, fake_imread(calls)))

    assert [(f.series_id, f.frame_suffix) for f in frames] == [
        (s, x) for s in ["000000", "000001", "000002", "000003", "000004"] for x in ["10", "11"]
    ]
    assert [f.frame_id for f in frames] == list(range(10))
    assert [round(f.capture_timestamp, 6) for f in frames] == [0.5 * i for i in range(10)]
    assert frames[0].capture_timestamp == 0.0


def test_custom_delta_and_loaded_sides():
    calls = []
    cfg = dict(load_dummy_capture_config(), timestamp_between_consecutive_frames=1.0)
    frames = read_all(DummyCapture(cfg, fake_imread(calls)))

    assert [f.capture_timestamp for f in frames] == [float(i) for i in range(10)]
    first = frames[0]
    assert first.image_left == ("img", str(PROJECT_ROOT / "data/dummy_data/image_2_left/000000_10.png"))
    assert first.image_right == ("img", str(PROJECT_ROOT / "data/dummy_data/image_3_right/000000_10.png"))
    assert first.ingest_time <= frames[-1].ingest_time  # monotonic clock


def test_read_returns_none_after_last_frame_and_stays_none():
    cap = DummyCapture(load_dummy_capture_config(), fake_imread([]))
    read_all(cap)
    assert cap.read() is None and cap.read() is None


def test_unreadable_image_raises_with_path():
    import pytest

    cap = DummyCapture(load_dummy_capture_config(), lambda p: None)
    with pytest.raises(ValueError, match="cannot read image: .*000000_10.png"):
        cap.read()
