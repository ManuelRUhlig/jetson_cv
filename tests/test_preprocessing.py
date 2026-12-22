import importlib

import pytest

from src.config import load_preprocessing_config
from src.data_types import Frame

Preprocessor = importlib.import_module("src.1_preprocessing.preprocessing").Preprocessor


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
