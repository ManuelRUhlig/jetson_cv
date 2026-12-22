"""JsonWriter: the output sink. Writes one JSON file per tracked frame under output/<run_id>/.

It runs as the last stage (the sink worker). Stage classes do not write files.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from src.config import PROJECT_ROOT


class JsonWriter:
    def __init__(self, output_dir, now=None, root=PROJECT_ROOT):
        stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
        self.run_dir = Path(root) / output_dir / stamp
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
        path = self.run_dir / f"{tracks.frame_id:06d}.json"
        with open(path, "x", encoding="utf-8") as f:  # "x": fails instead of overwriting
            json.dump(content, f)
