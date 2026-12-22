"""Load and validate the per-stage JSON configs under configs/.

Stdlib only. Relative paths in a config are not resolved here; consumers
join them with PROJECT_ROOT.
"""

import copy
import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"


class ConfigError(ValueError):
    pass


def _nonempty_str(v):
    return isinstance(v, str) and v.strip() != ""


def _str_list(v):
    return isinstance(v, list) and len(v) > 0 and all(_nonempty_str(x) for x in v)


def _bool(v):
    return type(v) is bool


def _num_gt0(v):
    return type(v) in (int, float) and math.isfinite(v) and v > 0


def _num_ge0(v):
    return type(v) in (int, float) and math.isfinite(v) and v >= 0


def _num_between(lo, hi):
    return lambda v: type(v) in (int, float) and math.isfinite(v) and lo <= v <= hi


def _int_min(lo):
    return lambda v: type(v) is int and v >= lo


def _int_between(lo, hi):
    return lambda v: type(v) is int and lo <= v <= hi


def _one_of(*options):
    return lambda v: isinstance(v, str) and v in options


def _frame_size(v):
    return v is None or (
        isinstance(v, list)
        and len(v) == 2
        and all(type(x) is int and x > 0 for x in v)
    )


# key: (default, check, rule shown in the error message)
WAIT_MS = (0, _num_ge0, "a number 0 or more (milliseconds)")  # per-frame stage wait

RUNTIME = {
    "input_source": ("dummy", _one_of("dummy", "camera"), '"dummy" or "camera"'),
    "queue_size": (2, _int_between(1, 2), "an integer 1 or 2"),
    "metrics_interval_s": (5, _num_gt0, "a number greater than 0"),
    "output_dir": ("output", _nonempty_str, "a non-empty string"),
    "save_annotated_images": (True, _bool, "true or false"),
}

DUMMY_CAPTURE = {
    "data_dir": ("data/dummy_data", _nonempty_str, "a non-empty string"),
    "left_subdir": ("image_2_left", _nonempty_str, "a non-empty string"),
    "right_subdir": ("image_3_right", _nonempty_str, "a non-empty string"),
    "series_ids": (
        ["000000", "000001", "000002", "000003", "000004"],
        _str_list,
        "a non-empty list of strings",
    ),
    "frame_suffixes": (["10", "11"], _str_list, "a non-empty list of strings"),
    "timestamp_between_consecutive_frames": (0.5, _num_gt0, "a number greater than 0"),
    "end_behavior": ("stop", _one_of("stop", "loop"), '"stop" or "loop"'),
    "wait_ms": WAIT_MS,
}

PREPROCESSING = {
    "frame_size": (None, _frame_size, "null or [width, height] with positive integers"),
    "crop": (False, _bool, "true or false"),
    "wait_ms": WAIT_MS,
}

OBJ_DETECT = {
    "model": ("yolo26n.pt", _nonempty_str, "a non-empty string"),
    "image_side": ("right", _one_of("left", "right"), '"left" or "right"'),
    "confidence_threshold": (0.8, _num_between(0, 1), "a number from 0 to 1"),
    "warmup_iterations": (3, _int_min(0), "an integer 0 or more"),
    "half": (True, _bool, "true or false"),
    "wait_ms": WAIT_MS,
}

OBJ_TRACK = {  # placeholder tracker: only the stage wait
    "wait_ms": WAIT_MS,
}


def _label(name, path):
    return str(Path(path) if path is not None else CONFIG_DIR / f"{name}.json")


def _load(name, schema, path=None):
    label = _label(name, path)
    try:
        raw = json.loads(Path(label).read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"{label}: cannot read file: {e}") from e
    except json.JSONDecodeError as e:
        raise ConfigError(f"{label}: invalid JSON: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{label}: top level must be a JSON object")
    for key in raw:
        if key not in schema:
            raise ConfigError(f"{label}: unknown key '{key}'")
    out = {}
    for key, (default, check, rule) in schema.items():
        if key not in raw:
            out[key] = copy.deepcopy(default)
            continue
        if not check(raw[key]):
            raise ConfigError(
                f"{label}: key '{key}' must be {rule}, got {raw[key]!r}"
            )
        out[key] = raw[key]
    return out


def load_runtime_config(path=None):
    cfg = _load("runtime", RUNTIME, path)
    if cfg["input_source"] == "camera":
        raise ConfigError(
            f"{_label('runtime', path)}: key 'input_source': "
            "camera input is not implemented"
        )
    return cfg


def load_dummy_capture_config(path=None):
    return _load("dummy_capture", DUMMY_CAPTURE, path)


def load_preprocessing_config(path=None):
    return _load("preprocessing", PREPROCESSING, path)


def load_detector_config(path=None):
    return _load("obj_detect", OBJ_DETECT, path)


def load_tracker_config(path=None):
    return _load("obj_track", OBJ_TRACK, path)
