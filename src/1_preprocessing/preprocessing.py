"""Preprocessor: pass-through stage. Resize and crop are not implemented yet.

No threads or queues here.
"""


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

    def process(self, frame):
        return frame
