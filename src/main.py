"""Entry point: python -m src.main

Loads and validates the configs, builds the stages, runs the pipeline in stop or loop
mode, and exits 0 after a clean stop. Ultralytics, torch and OpenCV are imported only
in main(), so importing this module (and the tests) does not need them.
"""

import importlib
import sys

from src.config import (
    CONFIG_DIR,
    PROJECT_ROOT,
    load_detector_config,
    load_dummy_capture_config,
    load_preprocessing_config,
    load_runtime_config,
    load_tracker_config,
)
from src.runtime.metrics import LatencyTap, Reporter
from src.runtime.output import JsonWriter
from src.runtime.pipeline import Pipeline

# Stage packages start with a digit, so they are imported by name.
DummyCapture = importlib.import_module("src.0_import.dummy_capture").DummyCapture
Preprocessor = importlib.import_module("src.1_preprocessing.preprocessing").Preprocessor
Detector = importlib.import_module("src.2_object_detection.obj_detect").Detector
Tracker = importlib.import_module("src.3_object_tracking.obj_track").Tracker

EXIT_OK, EXIT_RUN_FAILED, EXIT_STARTUP_FAILED = 0, 1, 2


def run(*, load_model, gpu_half_supported, imread, detector_cls, tracker_cls,
        config_dir=CONFIG_DIR, output_root=PROJECT_ROOT, now=None,
        install_sigint=True, err=sys.stderr, out=print):
    """Build and run the pipeline. Returns the exit code. Stage classes are passed in, so the
    detector or tracker can be swapped without touching the wiring below."""
    try:
        runtime = load_runtime_config(config_dir / "runtime.json")  # raises on camera input
        capture = DummyCapture(load_dummy_capture_config(config_dir / "dummy_capture.json"), imread)
        preprocessor = Preprocessor(load_preprocessing_config(config_dir / "preprocessing.json"))
        detector = detector_cls(
            load_detector_config(config_dir / "obj_detect.json"), load_model, gpu_half_supported
        )
        tracker = tracker_cls(load_tracker_config(config_dir / "obj_track.json"))
        writer = JsonWriter(runtime["output_dir"], now=now, root=output_root)
    except (ValueError, OSError, RuntimeError) as e:  # ConfigError is a ValueError
        print(f"startup failed: {e}", file=err)
        return EXIT_STARTUP_FAILED

    tap = LatencyTap(writer.write)
    pipeline = Pipeline(
        source=("capture", capture.read),
        stages=[
            ("preprocess", preprocessor.process),
            ("detect", detector.detect),
            ("track", tracker.update),
            ("sink", tap),
        ],
        queue_size=runtime["queue_size"],
        close_source=capture.close,
    )
    reporter = Reporter(pipeline, tap, runtime["metrics_interval_s"], out=out)
    if install_sigint:
        pipeline.install_sigint_handler()

    pipeline.start()
    reporter.start()  # also starts the measurement window, after the workers are running
    try:
        while any(w.thread.is_alive() for w in pipeline.workers):
            for w in pipeline.workers:
                w.thread.join(0.2)
        pipeline.join(0)  # raises RuntimeError if a stage failed
        code = EXIT_OK
    except (TimeoutError, RuntimeError) as e:
        print(f"run failed: {e}", file=err)
        code = EXIT_RUN_FAILED
    finally:
        reporter.stop()
    return code


def main():
    try:
        import cv2
        import torch
        from ultralytics import YOLO
    except ImportError as e:
        print(f"missing dependency: {e}", file=sys.stderr)
        return EXIT_STARTUP_FAILED
    return run(
        load_model=YOLO,
        gpu_half_supported=torch.cuda.is_available(),
        imread=cv2.imread,
        detector_cls=Detector,  # swap the detector here
        tracker_cls=Tracker,    # swap the tracker here
    )


if __name__ == "__main__":
    sys.exit(main())
