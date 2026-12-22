import pytest

from src.config import load_dummy_capture_config, PROJECT_ROOT
from src.stages.capture import DummyCapture


def cfg(**overrides):
    return dict(load_dummy_capture_config(), **{"wait_ms": 0, **overrides})  # no per-frame wait unless asked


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
    frames = read_all(DummyCapture(cfg(), fake_imread(calls)))

    assert [(f.series_id, f.frame_suffix) for f in frames] == [
        (s, x) for s in ["000000", "000001", "000002", "000003", "000004"] for x in ["10", "11"]
    ]
    assert [f.frame_id for f in frames] == list(range(10))
    assert [round(f.capture_timestamp, 6) for f in frames] == [0.5 * i for i in range(10)]
    assert frames[0].capture_timestamp == 0.0


def test_custom_delta_and_loaded_sides():
    calls = []
    frames = read_all(DummyCapture(cfg(timestamp_between_consecutive_frames=1.0), fake_imread(calls)))

    assert [f.capture_timestamp for f in frames] == [float(i) for i in range(10)]
    first = frames[0]
    assert first.image_left == ("img", str(PROJECT_ROOT / "data/dummy_data/image_2_left/000000_10.png"))
    assert first.image_right == ("img", str(PROJECT_ROOT / "data/dummy_data/image_3_right/000000_10.png"))
    assert first.ingest_time <= frames[-1].ingest_time  # monotonic clock


def test_read_returns_none_after_last_frame_and_stays_none():
    cap = DummyCapture(cfg(), fake_imread([]))
    read_all(cap)
    assert cap.read() is None and cap.read() is None


def test_loop_restarts_with_increasing_ids_and_timestamps():
    cap = DummyCapture(cfg(end_behavior="loop"), fake_imread([]))
    frames = [cap.read() for _ in range(25)]

    assert [f.frame_id for f in frames] == list(range(25))
    assert [round(f.capture_timestamp, 6) for f in frames] == [0.5 * i for i in range(25)]
    assert (frames[10].series_id, frames[10].frame_suffix) == ("000000", "10")


def make_dataset(tmp_path, names=None):
    """Write a fake dataset under tmp_path/data; names defaults to the 10 expected files."""
    c = cfg(data_dir="data")
    names = names if names is not None else [
        f"{s}_{x}.png" for s in c["series_ids"] for x in c["frame_suffixes"]
    ]
    for sub in (c["left_subdir"], c["right_subdir"]):
        (tmp_path / "data" / sub).mkdir(parents=True)
        for name in names:
            (tmp_path / "data" / sub / name).write_bytes(b"x")
    return c


def test_valid_fake_dataset_starts(tmp_path):
    cfg = make_dataset(tmp_path)
    assert len(read_all(DummyCapture(cfg, fake_imread([]), root=tmp_path))) == 10


def test_missing_image_fails_at_startup(tmp_path):
    import pytest

    cfg = make_dataset(tmp_path, names=[f"{s}_{x}.png" for s in ["000000"] for x in ["10"]])
    with pytest.raises(ValueError, match="missing image: .*000000_11.png"):
        DummyCapture(cfg, fake_imread([]), root=tmp_path)


def test_close_makes_read_return_none():
    cap = DummyCapture(cfg(end_behavior="loop"), fake_imread([]))
    assert cap.read() is not None
    cap.close()
    assert cap.read() is None


def test_unreadable_image_fails_at_startup(tmp_path):
    import pytest

    cfg = make_dataset(tmp_path)
    bad = str(tmp_path / "data" / "image_3_right" / "000001_10.png")
    imread = lambda p: None if p == bad else ("img", p)
    with pytest.raises(ValueError, match="unreadable image: .*image_3_right.*000001_10.png"):
        DummyCapture(cfg, imread, root=tmp_path)


def test_extra_png_fails_at_startup(tmp_path):
    import pytest

    cfg = make_dataset(tmp_path)
    (tmp_path / "data" / "image_2_left" / "000009_10.png").write_bytes(b"x")
    with pytest.raises(ValueError, match="unexpected image file: .*000009_10.png"):
        DummyCapture(cfg, fake_imread([]), root=tmp_path)


def test_missing_folder_fails_at_startup(tmp_path):
    import shutil

    import pytest

    cfg = make_dataset(tmp_path)
    shutil.rmtree(tmp_path / "data" / "image_2_left")
    with pytest.raises(ValueError, match="image folder not found"):
        DummyCapture(cfg, fake_imread([]), root=tmp_path)


@pytest.mark.parametrize("wait_ms, expected", [(100, [0.1, 0.1]), (0, [])])
def test_configured_wait_sleeps_once_per_frame(tmp_path, monkeypatch, wait_ms, expected):
    from src.stages import capture

    calls = []
    monkeypatch.setattr(capture.time, "sleep", calls.append)
    two = make_dataset(tmp_path, names=["000000_10.png", "000000_11.png"])
    c = dict(two, series_ids=["000000"], wait_ms=wait_ms)
    cap = DummyCapture(c, fake_imread([]), root=tmp_path)
    assert calls == []  # the startup file check does not wait
    assert len(read_all(cap)) == 2  # the final None after the last frame does not wait either
    assert calls == expected
