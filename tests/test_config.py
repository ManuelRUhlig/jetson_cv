import json

import pytest

from src import config
from src.config import ConfigError


def write(tmp_path, content):
    path = tmp_path / "cfg.json"
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    return path


def test_repo_configs_load_with_defaults():
    rt = config.load_runtime_config()
    assert rt["input_source"] == "dummy" and rt["queue_size"] == 2
    assert rt["save_annotated_images"] is True
    dc = config.load_dummy_capture_config()
    assert dc["timestamp_between_consecutive_frames"] == 0.5
    assert dc["end_behavior"] == "stop" and dc["wait_ms"] == 100
    assert config.load_preprocessing_config() == {"frame_size": None, "crop": False, "wait_ms": 100}
    det = config.load_detector_config()
    assert det["model"] == "yolo26n.pt" and det["image_side"] == "right"
    assert det["wait_ms"] == 100
    assert config.load_tracker_config() == {"wait_ms": 100}


def test_frame_size_accepts_positive_pair(tmp_path):
    cfg = config.load_preprocessing_config(write(tmp_path, {"frame_size": [640, 480], "crop": True}))
    assert cfg == {"frame_size": [640, 480], "crop": True, "wait_ms": 0}


def test_wait_ms_defaults_to_zero_when_missing(tmp_path):
    path = write(tmp_path, {})
    assert config.load_dummy_capture_config(path)["wait_ms"] == 0
    assert config.load_preprocessing_config(path)["wait_ms"] == 0
    assert config.load_tracker_config(path) == {"wait_ms": 0}
    assert config.load_detector_config(write(tmp_path, {"wait_ms": 2.5}))["wait_ms"] == 2.5


def test_detector_defaults_when_keys_missing(tmp_path):
    det = config.load_detector_config(write(tmp_path, {}))
    assert det == {
        "model": "yolo26n.pt",
        "image_side": "right",
        "confidence_threshold": 0.8,
        "warmup_iterations": 3,
        "half": True,
        "wait_ms": 0,
    }


def test_camera_input_rejected(tmp_path):
    with pytest.raises(ConfigError, match="camera input is not implemented") as e:
        config.load_runtime_config(write(tmp_path, {"input_source": "camera"}))
    assert "cfg.json" in str(e.value) and "input_source" in str(e.value)


@pytest.mark.parametrize(
    "loader, content, key",
    [
        (config.load_runtime_config, {"queue_size": 3}, "queue_size"),
        (config.load_runtime_config, {"queue_size": True}, "queue_size"),
        (config.load_runtime_config, {"metrics_interval_s": 0}, "metrics_interval_s"),
        (config.load_runtime_config, {"output_dir": ""}, "output_dir"),
        (config.load_runtime_config, {"input_source": "usb"}, "input_source"),
        (config.load_runtime_config, {"save_annotated_images": "yes"}, "save_annotated_images"),
        (config.load_dummy_capture_config, {"end_behavior": "repeat"}, "end_behavior"),
        (config.load_dummy_capture_config, {"series_ids": []}, "series_ids"),
        (config.load_dummy_capture_config, {"series_ids": [0]}, "series_ids"),
        (config.load_dummy_capture_config, {"timestamp_between_consecutive_frames": -1}, "timestamp_between_consecutive_frames"),
        (config.load_preprocessing_config, {"frame_size": [0, 10]}, "frame_size"),
        (config.load_preprocessing_config, {"frame_size": [10]}, "frame_size"),
        (config.load_preprocessing_config, {"crop": "no"}, "crop"),
        (config.load_preprocessing_config, {"wait_ms": -1}, "wait_ms"),
        (config.load_preprocessing_config, {"wait_ms": "100"}, "wait_ms"),
        (config.load_preprocessing_config, {"wait_ms": True}, "wait_ms"),
        (config.load_preprocessing_config, {"wait_ms": float("inf")}, "wait_ms"),
        (config.load_dummy_capture_config, {"wait_ms": -1}, "wait_ms"),
        (config.load_dummy_capture_config, {"wait_ms": "100"}, "wait_ms"),
        (config.load_dummy_capture_config, {"wait_ms": True}, "wait_ms"),
        (config.load_dummy_capture_config, {"wait_ms": float("inf")}, "wait_ms"),
        (config.load_detector_config, {"wait_ms": -1}, "wait_ms"),
        (config.load_detector_config, {"wait_ms": "100"}, "wait_ms"),
        (config.load_detector_config, {"wait_ms": True}, "wait_ms"),
        (config.load_detector_config, {"wait_ms": float("nan")}, "wait_ms"),
        (config.load_tracker_config, {"wait_ms": -1}, "wait_ms"),
        (config.load_tracker_config, {"wait_ms": "100"}, "wait_ms"),
        (config.load_tracker_config, {"wait_ms": False}, "wait_ms"),
        (config.load_tracker_config, {"wait_ms": float("inf")}, "wait_ms"),
        (config.load_detector_config, {"image_side": "center"}, "image_side"),
        (config.load_detector_config, {"confidence_threshold": 1.5}, "confidence_threshold"),
        (config.load_detector_config, {"warmup_iterations": -1}, "warmup_iterations"),
        (config.load_detector_config, {"model": ""}, "model"),
        (config.load_detector_config, {"half": 1}, "half"),
        (config.load_tracker_config, {"max_age": 3}, "max_age"),
    ],
)
def test_invalid_values_name_file_and_key(tmp_path, loader, content, key):
    with pytest.raises(ConfigError) as e:
        loader(write(tmp_path, content))
    assert "cfg.json" in str(e.value)
    assert f"'{key}'" in str(e.value)


def test_unknown_key_and_non_object_rejected(tmp_path):
    with pytest.raises(ConfigError, match="unknown key 'typo'"):
        config.load_detector_config(write(tmp_path, {"typo": 1}))
    with pytest.raises(ConfigError, match="top level must be a JSON object"):
        config.load_detector_config(write(tmp_path, "[]"))
    with pytest.raises(ConfigError, match="invalid JSON"):
        config.load_detector_config(write(tmp_path, "{"))
    with pytest.raises(ConfigError, match="cannot read file"):
        config.load_detector_config(tmp_path / "missing.json")
