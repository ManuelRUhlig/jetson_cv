"""Detector: runs YOLO on the one image chosen by image_side, with a configurable wait per
frame (not during warmup). No threads or queues here.

The model loader and the GPU half-precision check are passed in (ultralytics and
torch are imported in main), so this module imports without them.
"""

import logging
import time

import numpy as np

from src.config import PROJECT_ROOT
from src.data_types import Detections

log = logging.getLogger(__name__)
WARMUP_IMAGE = np.zeros((640, 640, 3), dtype=np.uint8)  # warmup input; never a frame image


class Detector:
    def __init__(self, config, load_model, gpu_half_supported, root=PROJECT_ROOT):
        self._model_name = config["model"]
        path = root / self._model_name
        # A relative path that exists under the project root is used; other names (e.g. yolo26n.pt) go to the loader as they are.
        model_ref = str(path) if path.exists() else self._model_name
        try:
            self._model = load_model(model_ref)
        except Exception as e:
            raise RuntimeError(f"model {self._model_name!r} failed to load: {e}") from e

        self._side = config["image_side"]
        self._conf = config["confidence_threshold"]
        self._wait_s = config.get("wait_ms", 0) / 1000
        self._half = config["half"] and gpu_half_supported
        if config["half"] and not gpu_half_supported:
            log.warning("half precision not supported on this GPU; using full precision")

        try:
            for _ in range(config["warmup_iterations"]):
                self._predict(WARMUP_IMAGE)
        except Exception as e:
            raise RuntimeError(f"model {self._model_name!r} failed to warm up: {e}") from e

    def _predict(self, image):
        return self._model.predict(image, conf=self._conf, half=self._half, verbose=False)[0]

    def detect(self, frame):
        if self._wait_s > 0:
            time.sleep(self._wait_s)
        image = frame.image_left if self._side == "left" else frame.image_right
        return Detections(
            frame_id=frame.frame_id,
            capture_timestamp=frame.capture_timestamp,
            series_id=frame.series_id,
            frame_suffix=frame.frame_suffix,
            ingest_time=frame.ingest_time,
            image_side=self._side,
            model=self._model_name,
            model_result=self._predict(image),
        )
