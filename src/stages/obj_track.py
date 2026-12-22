"""Tracker: placeholder that forwards detections unchanged. A real tracker replaces it later.

No threads or queues here. config is the obj_track.json dict, which has no keys yet.
"""

from src.data_types import Tracks


class Tracker:
    def __init__(self, config):
        self._config = config

    def update(self, detections):
        return Tracks(
            frame_id=detections.frame_id,
            capture_timestamp=detections.capture_timestamp,
            series_id=detections.series_id,
            frame_suffix=detections.frame_suffix,
            ingest_time=detections.ingest_time,
            detections=detections,
        )
