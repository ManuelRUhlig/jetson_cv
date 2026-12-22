"""Tracker: placeholder that forwards detections unchanged. A real tracker replaces it later.

No threads or queues here. config is the obj_track.json dict; its only key is wait_ms, a
configurable wait per frame.
"""

import time

from src.data_types import Tracks


class Tracker:
    def __init__(self, config):
        self._config = config
        self._wait_s = config.get("wait_ms", 0) / 1000

    def update(self, detections):
        if self._wait_s > 0:
            time.sleep(self._wait_s)
        return Tracks(
            frame_id=detections.frame_id,
            capture_timestamp=detections.capture_timestamp,
            series_id=detections.series_id,
            frame_suffix=detections.frame_suffix,
            ingest_time=detections.ingest_time,
            detections=detections,
        )
