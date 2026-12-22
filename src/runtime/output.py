"""JsonWriter: the output sink. Writes one JSON file per tracked frame under output/<run_id>/,
and optionally one annotated PNG per frame next to it.

It runs as the last stage (the sink worker). Stage classes do not write files.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.config import PROJECT_ROOT

BOX_COLOR = (0, 255, 0)  # BGR


def _as_list(values):
    """Boxes data as a Python list: works for torch tensors, numpy arrays and lists."""
    if hasattr(values, "cpu"):
        values = values.cpu().numpy()
    return np.asarray(values).tolist()


def annotate(image, result):
    """Copy of image with each box of result drawn as '<class name> <confidence>'.

    Returns (annotated_image, number_of_boxes_drawn). cv2 is imported here, so importing
    this module does not need OpenCV.
    """
    import cv2

    canvas = image.copy()
    boxes = result.boxes
    if boxes is None:
        return canvas, 0
    xyxy = _as_list(boxes.xyxy)
    conf = _as_list(boxes.conf)
    cls = _as_list(boxes.cls)
    names = result.names
    for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
        top_left = (int(x1), int(y1))
        cv2.rectangle(canvas, top_left, (int(x2), int(y2)), BOX_COLOR, 2)
        label = f"{names[int(k)]} {c:.2f}"
        cv2.putText(canvas, label, (top_left[0], max(top_left[1] - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, BOX_COLOR, 1)
    return canvas, len(xyxy)


class JsonWriter:
    def __init__(self, output_dir, now=None, root=PROJECT_ROOT, save_annotated=False):
        stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
        self.run_dir = Path(root) / output_dir / stamp
        self._save_annotated = save_annotated
        # Fail at startup, not on the first write: create the folder and prove it is writable.
        self.run_dir.mkdir(parents=True, exist_ok=True)
        probe = self.run_dir / ".write_check"
        probe.write_text("")
        probe.unlink()

    def write(self, tracks):
        d = tracks.detections
        content = {
            "frame_id": tracks.frame_id,
            "series_id": tracks.series_id,
            "frame_suffix": tracks.frame_suffix,
            "capture_timestamp": tracks.capture_timestamp,
            "image_side": d.image_side,
            "model": d.model,
            "results": json.loads(d.model_result.to_json()) or [],
        }
        stem = f"{tracks.frame_id:06d}"
        with open(self.run_dir / f"{stem}.json", "x", encoding="utf-8") as f:  # "x": never overwrite
            json.dump(content, f)
        if self._save_annotated:
            self._write_png(stem, d.model_result)

    def _write_png(self, stem, result):
        import cv2

        # The image the detector ran on, as Ultralytics keeps it (BGR, same size).
        canvas, _ = annotate(result.orig_img, result)
        ok, buf = cv2.imencode(".png", canvas)
        if not ok:
            raise RuntimeError(f"cannot encode annotated image {stem}.png")
        with open(self.run_dir / f"{stem}.png", "xb") as f:  # "x": never overwrite
            f.write(buf.tobytes())
