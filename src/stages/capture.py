"""DummyCapture: reads the static stereo pairs in data/dummy_data, one per read(),
with a configurable wait per frame.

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
        self._loop = config["end_behavior"] == "loop"
        self._next = 0  # index into _order for the next read
        self._frame_id = 0
        self._closed = False
        self._wait_s = config.get("wait_ms", 0) / 1000
        self._check_files()

    def close(self):
        """Release the capture. Later read() calls return None. Holds no open files, so nothing else to free."""
        self._closed = True

    def _check_files(self):
        """Fail at startup on a missing, unreadable or unexpected image."""
        names = {f"{series}_{suffix}.png" for series, suffix in self._order}
        for folder in (self._left_dir, self._right_dir):
            if not folder.is_dir():
                raise ValueError(f"image folder not found: {folder}")
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() == ".png" and path.name not in names:
                    raise ValueError(f"unexpected image file: {path}")
            for name in sorted(names):
                path = folder / name
                if not path.is_file():
                    raise ValueError(f"missing image: {path}")
                # shortcut: decodes each image once at startup and discards it, to catch corrupt files early; a header-only check would be cheaper, upgrade if startup time matters.
                if self._imread(str(path)) is None:
                    raise ValueError(f"unreadable image: {path}")

    def read(self):
        """Return the next Frame, or None after the last one (stop mode) or after close()."""
        if self._closed:
            return None
        if self._next >= len(self._order):
            if not self._loop:
                return None
            self._next = 0  # loop: restart the data; frame_id and timestamps keep counting
        if self._wait_s > 0:
            time.sleep(self._wait_s)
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
