"""Preprocessor: pass-through stage with a configurable wait per frame.

Resize and crop are not implemented yet. No threads or queues here.
"""

import time


class Preprocessor:
    def __init__(self, config):
        # Refuse settings this stage cannot apply, instead of silently ignoring them.
        if config["frame_size"] is not None:
            raise ValueError(
                "preprocessing.json: key 'frame_size' is not implemented yet, use null"
            )
        if config["crop"]:
            raise ValueError(
                "preprocessing.json: key 'crop' is not implemented yet, use false"
            )
        self._wait_s = config.get("wait_ms", 0) / 1000

    def process(self, frame):
        if self._wait_s > 0:
            time.sleep(self._wait_s)
        return frame
