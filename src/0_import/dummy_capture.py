"""DummyCapture: reads the static stereo pairs in data/dummy_data, one per read().

No threads or queues here. The image loader is passed in (cv2.imread in main).
"""

import time

from src.config import PROJECT_ROOT
from src.data_types import Frame


class DummyCapture:
    def __init__(self, config, imread, root=PROJECT_ROOT):
        data_dir = root / config["data_dir"]
        self._left_dir = data_dir / config["left_subdir"]
        self._right_dir = data_dir / config["right_subdir"]
        self._delta = config["timestamp_between_consecutive_frames"]
        # Series ascending, then suffixes ascending: _10 before _11.
        self._order = [
            (series, suffix)
            for series in sorted(config["series_ids"])
            for suffix in sorted(config["frame_suffixes"])
        ]
        self._imread = imread
        self._next = 0  # index into _order for the next read
        self._frame_id = 0

    def read(self):
        """Return the next Frame, or None after the last one."""
        if self._next >= len(self._order):
            return None
        series, suffix = self._order[self._next]
        name = f"{series}_{suffix}.png"
        left = self._load(self._left_dir / name)
        right = self._load(self._right_dir / name)
        frame = Frame(
            frame_id=self._frame_id,
            capture_timestamp=self._frame_id * self._delta,
            series_id=series,
            frame_suffix=suffix,
            image_left=left,
            image_right=right,
            ingest_time=time.monotonic(),
        )
        self._next += 1
        self._frame_id += 1
        return frame

    def _load(self, path):
        image = self._imread(str(path))
        if image is None:
            raise ValueError(f"cannot read image: {path}")
        return image
