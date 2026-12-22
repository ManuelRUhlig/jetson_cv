"""Frame, Detections and Tracks: the data passed between stages.

Image arrays are numpy arrays (BGR, as cv2.imread returns them). The
ultralytics Results object is typed as Any so this module imports without torch.
"""

from dataclasses import dataclass
from typing import Any


@dataclass
class Frame:
    frame_id: int
    capture_timestamp: float
    series_id: str
    frame_suffix: str
    image_left: Any
    image_right: Any
    ingest_time: float  # time.monotonic() when the frame was read


@dataclass
class Detections:
    frame_id: int
    capture_timestamp: float
    series_id: str
    frame_suffix: str
    ingest_time: float
    image_side: str  # "left" or "right"
    model: str
    model_result: Any  # unmodified ultralytics.engine.results.Results


@dataclass
class Tracks:
    frame_id: int
    capture_timestamp: float
    series_id: str
    frame_suffix: str
    ingest_time: float
    detections: Detections
