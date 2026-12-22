
import pytest

from src.config import load_preprocessing_config
from src.data_types import Frame

from src.stages.preprocessing import Preprocessor


def make_frame():
    return Frame(0, 0.0, "000000", "10", object(), object(), 1.0)


def test_default_config_returns_identical_frame():
    frame = make_frame()
    assert Preprocessor(load_preprocessing_config()).process(frame) is frame


@pytest.mark.parametrize(
    "content, key",
    [
        ({"frame_size": [640, 480]}, "frame_size"),
        ({"crop": True}, "crop"),
    ],
)
def test_unimplemented_settings_are_refused(tmp_path, content, key):
    import json

    path = tmp_path / "p.json"
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match=f"preprocessing.json: key '{key}' is not implemented"):
        Preprocessor(load_preprocessing_config(path))


def test_configured_wait_sleeps_once_per_frame(monkeypatch):
    from src.stages import preprocessing

    calls = []
    monkeypatch.setattr(preprocessing.time, "sleep", calls.append)
    stage = Preprocessor(dict(load_preprocessing_config(), wait_ms=100))
    frame = make_frame()
    assert stage.process(frame) is frame
    stage.process(frame)
    assert calls == [0.1, 0.1]


def test_zero_wait_does_not_sleep(monkeypatch):
    from src.stages import preprocessing

    calls = []
    monkeypatch.setattr(preprocessing.time, "sleep", calls.append)
    stage = Preprocessor(dict(load_preprocessing_config(), wait_ms=0))
    stage.process(make_frame())
    assert calls == []
