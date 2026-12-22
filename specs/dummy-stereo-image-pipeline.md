# CV Perception Pipeline POC: Round 1 (Dummy Stereo Input)

**Status:** Draft

## Summary

Build a Python proof of concept for a perception pipeline made of small, swappable stages that run on separate threads and are connected by bounded queues. Round 1 reads the static stereo images in `data/dummy_data`, assigns relative timestamps, passes each frame through a preprocessing stage, runs YOLO object detection on one configured camera side, passes the detections through a placeholder tracker, and writes the raw Ultralytics output to JSON files under `output/`. A live camera is described for context only and is not implemented in round 1. Every stage and the runtime have their own JSON config file.

## Goals

- Run the pipeline end to end on the dummy dataset (10 frames).
- One small class per stage, testable without threads or queues.
- One JSON config file per stage plus one for the runtime, validated before start.
- Keep frame IDs and timestamps attached to every result.
- Provide per-stage timing metrics so later optimization is data-driven.

## Non-goals

- Live camera input (`CameraCapture`). It is out of round 1. See "Camera (context only)".
- Multiprocessing, shared-memory frames, TensorRT/ONNX export, batching, multi-camera support.
- Real object tracking, depth estimation, collision-time estimation, braking control.
- Any claim that the prototype is suitable for safety-critical or vehicle use.

## Dataset

The data lives in `data/dummy_data/`:

- Left images: `data/dummy_data/image_2_left/`
- Right images: `data/dummy_data/image_3_right/`
- Five series, `000000` to `000004`. The first number in the filename is the series.
- Each series has two consecutive frames per camera, with filename suffixes `_10` and `_11`: `000000_10.png`, `000000_11.png`, and so on.
- The two folders contain identical filenames. Total: 10 frames per side.

Frame order: ascending series, then `_10` before `_11`. The order is `000000_10`, `000000_11`, `000001_10`, ..., `000004_11`.

Timestamp rule: the first frame has `capture_timestamp = 0.0`. Each following frame has the previous timestamp plus `timestamp_between_consecutive_frames`. With the value in `configs/dummy_capture.json` (0.1 s), the timestamps are `0.0, 0.1, ..., 0.9`. If the key is missing, the loader default of 0.5 s gives `0.0, 0.5, ..., 4.5`. The delta applies between every pair of consecutive frames, including across series boundaries.

Both images of a frame are loaded and carried in the `Frame`, but the detector uses only the one selected by `image_side`.

## Pipeline stages

1. **Dummy capture (round 1):** read frames from `data/dummy_data` and assign timestamps.
2. **Camera capture (context only, not built):** read frames from a camera as fast as possible.
3. **Preprocess:** light operations such as resize and crop. The default configuration is a pass-through.
4. **Detect:** run a YOLO object detection model on one image of the frame.
5. **Track:** placeholder that forwards detections unchanged. A real tracker replaces it later.
6. **Output sink:** write the raw detection output to JSON files.
7. **Later stages:** out of scope. The pipeline stays extensible so stages can be appended.

## Architecture

### Stage classes

One small class per stage, all with a common stage interface. Stage classes contain no threading or queue logic.

- `DummyCapture.read() -> Frame | None` (returns `None` when data is exhausted and `end_behavior` is `stop`)
- `Preprocessor.process(frame) -> Frame`
- `Detector.detect(frame) -> Detections`
- `Tracker.update(detections) -> Tracks`

The capture implementation owns and releases its resources.

Data types:

- `Frame`: `frame_id` (int, starts at 0, increases by 1, never resets), `capture_timestamp` (float seconds, per the timestamp rule), `series_id` (str, e.g. `"000000"`), `frame_suffix` (str, `"10"` or `"11"`), `image_left` and `image_right` (numpy arrays, BGR as returned by `cv2.imread`).
- `Detections`: `frame_id`, `capture_timestamp`, `series_id`, `frame_suffix`, `image_side`, `model`, and `model_result` (the unmodified `ultralytics.engine.results.Results` object for the selected image).
- `Tracks`: `frame_id`, `capture_timestamp`, `series_id`, `frame_suffix`, and `detections` (the `Detections` forwarded by the placeholder tracker).

### Runner layer

A generic `StageWorker` wraps a stage and owns its thread and queue interaction. It records each stage call's processing time. Transform stages read from the input queue, call the stage method, and write to the output queue. The capture worker repeatedly calls `read()` and writes frames to its output queue. When `read()` returns `None`, the capture worker sends the shutdown sentinel downstream and exits.

`Pipeline` builds the workers, connects bounded queues, starts them, and stops and joins them. Workers use a stop event and a sentinel for orderly shutdown. Shutdown releases the capture resource and unblocks a pending read.

The output sink runs on the last worker (after the tracker) and is not part of the stage classes. It calls the JSON writer for each `Tracks` item.

### Data flow

```text
DummyCapture thread -> queue -> Preprocess thread -> queue -> Detect thread -> queue -> Track thread -> output sink (JSON files)
```

## Concurrency model

- Use `threading.Thread` for all stages.
- If profiling shows a pure-Python CPU-heavy stage is the bottleneck, move only that stage to a process later. Do not add multiprocessing now.

## Queue rules

- Queues are bounded. `queue_size` is configurable and must be 1 or 2.
- When a queue is full, discard the oldest pending frame and insert the newest. Never block capture on a full output queue.
- Provide a helper `put_latest(queue, item)` for this behavior.
- Shutdown sentinels are never discarded as ordinary frames. Make room by discarding a pending frame if needed.
- Queue operations and dropped-frame counts are thread-safe.

Note for round 1: drop-oldest applies in `stop` mode too. When detection is slower than capture, fewer than 10 outputs can occur. This is accepted behavior, not an error. Tests that check the full set of outputs use a fast stub detector.

## Performance rules

- Frames are numpy arrays. Pass references between stages and avoid copying image data.
- Do not log or print inside the hot loop.
- Warm up YOLO before collecting measurements. When `half` is true, use half precision on the GPU when supported. If it is not supported, fall back to full precision and log one warning at startup.
- Keep preprocessing minimal. Resize at most once, in one stage.

## Instrumentation

- Measure average and p95 processing time per stage.
- Measure output FPS and end-to-end latency from `capture_timestamp` to track output. The dummy `capture_timestamp` is a synthetic relative time, so end-to-end latency uses a separate monotonic `ingest_time` stored on `Frame` when it is read. Timing uses a monotonic clock.
- Print a report every `metrics_interval_s` seconds, outside the hot path, and once at shutdown.
- Warmup is excluded from the reported measurements.

## Configuration

Each stage has its own JSON file under `configs/` at the project root. A file is loaded and passed only to its own stage. No shared pipeline config exists besides `runtime.json`. Relative paths in a config resolve from the project root.

| File | Used by |
| --- | --- |
| `configs/runtime.json` | `Pipeline`, output sink, metrics |
| `configs/dummy_capture.json` | `DummyCapture` |
| `configs/camera_capture.json` | `CameraCapture` (context only, not read in round 1) |
| `configs/preprocessing.json` | `Preprocessor` |
| `configs/obj_detect.json` | `Detector` |
| `configs/obj_track.json` | `Tracker` |

`configs/runtime.json`:

```json
{
  "input_source": "dummy",
  "queue_size": 2,
  "metrics_interval_s": 5,
  "output_dir": "output",
  "save_annotated_images": true
}
```

- `input_source`: `"dummy"` or `"camera"`. Round 1 supports only `"dummy"`. `"camera"` fails validation with a clear "camera input is not implemented" error.
- `queue_size`: integer, 1 or 2.
- `metrics_interval_s`: number greater than 0.
- `output_dir`: non-empty path string.
- `save_annotated_images`: boolean, default true. When true, the output sink also writes an annotated `<frame_id as 6 digits>.png` next to each JSON file.
- `runtime.json` has no `wait_ms`.

`configs/dummy_capture.json`:

```json
{
  "data_dir": "data/dummy_data",
  "left_subdir": "image_2_left",
  "right_subdir": "image_3_right",
  "series_ids": ["000000", "000001", "000002", "000003", "000004"],
  "frame_suffixes": ["10", "11"],
  "timestamp_between_consecutive_frames": 0.1,
  "end_behavior": "stop",
  "wait_ms": 100
}
```

- `timestamp_between_consecutive_frames`: number in seconds, greater than 0. The repo config sets 0.1. A missing key defaults to 0.5.
- `end_behavior`: `"stop"` or `"loop"`, default `"stop"`. With `stop`, the pipeline shuts down cleanly after the last frame is processed. With `loop`, capture restarts at the first frame, `frame_id` and `capture_timestamp` keep increasing without reset, and the pipeline runs until Ctrl+C.
- Each listed series and suffix must exist as `<series>_<suffix>.png` in both subdirectories. A missing, unreadable, or unexpected file (not in the lists) is an error at startup. The pipeline never silently produces fewer or more than the expected frames.

`configs/preprocessing.json`:

```json
{
  "wait_ms": 0
}
```

- `frame_size`: `null` (no resize) or `[width, height]` positive integers, default `null`. `crop`: boolean, default false. The repo config omits both, so the defaults apply. With the defaults, `process(frame)` returns the same frame object.

`configs/obj_detect.json`:

```json
{
  "model": "yolo26s.pt",
  "image_side": "right",
  "confidence_threshold": 0.4,
  "warmup_iterations": 3,
  "half": false,
  "wait_ms": 0
}
```

- `model`: non-empty model name or path. The repo config sets `yolo26s.pt`. A missing key defaults to `yolo26n.pt`. A relative path resolves from the project root. If that file exists it is loaded; otherwise the value is passed to Ultralytics as a model name. Model weights live in the project root: `yolo26s.pt` and `yolo26m.pt` are committed there. `yolo26n.pt` in the project root is ignored by git (`.gitignore`); only `scripts/yolo26n.pt` is committed. `scripts/config.json` still uses `yolo26n.pt` for `scripts/predict.py`.
- `image_side`: exactly `"left"` or `"right"`, default `"right"`. The detector runs inference once per frame on that image only. It never runs on the other image.
- `confidence_threshold`: number in [0, 1]. The repo config sets 0.4. A missing key defaults to 0.8.
- `warmup_iterations`: integer, 0 or more.
- `half`: boolean. Used only when a GPU supports it. The repo config sets false. A missing key defaults to true.

`configs/obj_track.json`:

```json
{
  "wait_ms": 0
}
```

The placeholder tracker's only key is `wait_ms`. Unknown keys are rejected.

`configs/camera_capture.json` (context only, not validated or read in round 1):

```json
{
  "source": 0,
  "resolution": [1280, 720],
  "fps": 30
}
```

### Per-stage wait (`wait_ms`)

`dummy_capture.json`, `preprocessing.json`, `obj_detect.json`, and `obj_track.json` each have a `wait_ms` key. It must be a finite number of 0 or more (milliseconds); booleans, strings, negative values, NaN, and infinity are rejected. A missing key defaults to 0. Each stage sleeps `wait_ms / 1000` seconds once per frame; 0 means no sleep. `runtime.json` has no `wait_ms`.

Values in the repo configs:

| Config | `wait_ms` |
| --- | --- |
| `dummy_capture.json` | 100 |
| `preprocessing.json` | 0 |
| `obj_detect.json` | 0 |
| `obj_track.json` | 0 |

Tests that need exact frame counts set `wait_ms` to 0 in every stage config, so the waits cannot cause drop-oldest to drop frames.

All configs are validated before any thread starts. Invalid or unknown keys, wrong types, and out-of-range values fail with an error that names the file and the key.

## Output

The output sink writes one JSON file per tracked frame:

```text
output/<run_id>/<frame_id as 6 digits>.json
```

`run_id` is the UTC start time formatted `YYYYMMDDTHHMMSSZ`. `output/` is created if missing and is listed in `.gitignore`. A run never overwrites files from an earlier run.

File content:

```json
{
  "frame_id": 0,
  "series_id": "000000",
  "frame_suffix": "10",
  "capture_timestamp": 0.0,
  "image_side": "right",
  "model": "yolo26s.pt",
  "results": []
}
```

`results` is the JSON produced by `Results.to_json()` of the unmodified Ultralytics `Results` object for the selected image, parsed into a JSON value. It is kept as Ultralytics returns it, with no renaming or filtering. If nothing is detected, `results` is an empty list.

Writes happen on the last worker thread, not in a stage class. A write failure is reported and stops the pipeline cleanly.

## Suggested file layout

```text
src/
  stages/
    capture.py          # DummyCapture (CameraCapture later)
    preprocessing.py
    obj_detect.py
    obj_track.py
  runtime/
    worker.py
    pipeline.py
    queues.py
    metrics.py
    output.py           # JSON writer
  config.py             # loading and validation
  main.py               # entry point: python -m src.main
configs/
  runtime.json
  dummy_capture.json
  camera_capture.json
  preprocessing.json
  obj_detect.json
  obj_track.json
tests/
```

The pipeline entry point is `src/main.py`, run as `python -m src.main`. `main.py` builds the stages from their config files; swapping the detector or tracker means changing one line in `main.py`.

`src/config.py` stays directly under `src/`. It is shared by all stages and the runtime, so it is not placed in `stages/` or `runtime/`. Its loaders and validation use the standard library only.

## Functional requirements

1. FR-1: The system shall load one JSON config per stage and one for the runtime from `configs/` and pass each only to its own component.
2. FR-2: The system shall validate all configs before starting any thread and report the file and key of each invalid setting.
3. FR-3: `DummyCapture` shall emit the 10 frames in order: series ascending, `_10` before `_11`.
4. FR-4: `DummyCapture` shall set the first frame's `capture_timestamp` to 0.0 and each following frame's to the previous value plus `timestamp_between_consecutive_frames`.
5. FR-5: With `end_behavior: "stop"`, the pipeline shall read all 10 frames, process up to 10 of them (frames dropped under queue overflow are not processed), and shut down cleanly. With `"loop"`, it shall repeat the dataset with increasing `frame_id` and timestamps until Ctrl+C.
6. FR-6: The system shall fail at startup when an expected image is missing or unreadable, or when an unexpected image file is present in either image folder.
7. FR-7: `Preprocessor` shall return the frame unchanged when `frame_size` is `null` and `crop` is false.
8. FR-8: `Detector` shall run inference once per frame on the image selected by `image_side` and never on the other image.
9. FR-9: `Detections` shall carry the unmodified Ultralytics `Results` object, plus frame ID, series ID, suffix, timestamp, side, and model.
10. FR-10: `Tracker.update` shall forward the detections unchanged inside `Tracks`.
11. FR-11: The output sink shall write one JSON file per frame at `output/<run_id>/<frame_id>.json` with the content specified in "Output".
12. FR-12: `runtime.json` `input_source: "camera"` shall fail validation with "camera input is not implemented".
13. FR-13: The system shall use bounded queues of the configured size and drop the oldest pending frame when a queue is full.
14. FR-14: Ctrl+C shall stop and join all workers and release capture resources without hanging.
15. FR-15: The system shall print per-stage average and p95 processing time, output FPS, and end-to-end latency every `metrics_interval_s` and at shutdown, excluding warmup.

## Non-functional requirements

- No printing or logging inside the hot loop.
- Image data is passed by reference; no copies between stages.
- Errors name the offending file, config key, or image path.

## Acceptance criteria

1. Given default configs and `end_behavior: "stop"`, when the pipeline runs, then it exits with code 0 and up to 10 JSON files exist in one `output/<run_id>/` folder. Each file's `frame_id` is in 0 to 9, ids are unique and increasing, and file count equals frames read minus frames dropped (verifies FR-3, FR-5, FR-11). With a fast stub detector, exactly 10 files exist with `frame_id` 0 to 9.
2. Given the repo `timestamp_between_consecutive_frames` of 0.1, when the files are read, then `capture_timestamp` values are `0.0, 0.1, 0.2, ..., 0.9`. With the key missing (default 0.5), they are `0.0, 0.5, 1.0, ..., 4.5`.
3. Given `timestamp_between_consecutive_frames: 1.0`, then timestamps are `0.0, 1.0, ..., 9.0`.
4. Given `image_side: "left"`, when running with a model stub, then the stub receives only left images (10 calls); with `"right"`, only right images.
5. Given `obj_detect.json` without `image_side` or `model`, when it is loaded, then `image_side` is `"right"` and `model` is `"yolo26n.pt"`. The repo `obj_detect.json` sets `model` to `"yolo26s.pt"`.
6. Given `end_behavior: "loop"`, when 25 frames have been processed and Ctrl+C is sent, then `frame_id` 0 to 24 exist with increasing timestamps and all threads join.
7. Given a missing image, an unreadable image, or an extra `.png` in an image folder, when starting, then startup fails with an error naming the path and no thread runs.
8. Given `input_source: "camera"`, when starting, then validation fails with "camera input is not implemented".
9. Given an unknown key or wrong type in any config, when starting, then validation fails naming the file and key.
10. Given default preprocessing config, when a frame is processed, then the returned frame is the identical object.
11. Given a slow detector stub and `queue_size: 1`, then queued items never exceed 1 and the oldest pending frame is dropped.
12. Given a stage stub, each stage class can be unit tested without threads or queues.
13. The metrics report shows per-stage average and p95, FPS, and latency, and excludes warmup.
14. Given a stage config without `wait_ms`, when it is loaded, then `wait_ms` is 0. Given `wait_ms` that is negative, a string, a boolean, NaN, or infinity, then validation fails naming the file and `wait_ms`. Given `wait_ms: 100`, the stage sleeps 0.1 s once per frame.

## Affected code

Current state: `src/` is empty, `tests/` has only `placeholder.txt`, and `scripts/predict.py` shows the existing use of `ultralytics.YOLO` with `model` from `scripts/config.json` (`yolo26n.pt`). Everything above is new. Add `output/` to `.gitignore`. `opencv-python`, `ultralytics`, `numpy`, and `torch` are already in `requirements.txt`.

## Edge cases and error handling

- No detections in a frame: write the file with `results: []`.
- Model fails to load or warm up: fail before starting the capture thread.
- Image side stored in the frame but unused image is not copied.
- Output directory not writable: fail at startup, not on the first write.
- Ctrl+C during `loop` or `stop`: orderly shutdown, files already written stay.

## Test plan

Unit tests, no real YOLO inference (use a stub detector or a fake model):

- Config loading, defaults, unknown keys, wrong types, ranges, including `wait_ms` in each stage config.
- `DummyCapture` order, timestamps for default and custom delta, `stop` and `loop`, missing/unreadable/extra files.
- `Preprocessor` pass-through.
- `Detector` left/right selection and carrying the raw result.
- `Tracker` pass-through.
- `put_latest` behavior, sentinel handling, dropped-frame counts.
- JSON writer path, naming, and content.

Integration tests:

- Full pipeline with a fast stub detector (returns immediately, so no drops), `stop` and `loop`, checks output files. Exact-count assertions (10 files) use this stub only and set `wait_ms` to 0 in every stage config; runs with a real model assert "up to 10".
- Shutdown with Ctrl+C equivalent (stop event), no hanging threads.
- One optional real-model smoke test marked separately (needs the weights of the model in `obj_detect.json`, currently `yolo26s.pt` in the project root, and GPU or CPU).

## Camera (context only)

A later round adds `CameraCapture.read() -> Frame` for a camera or video file with `configs/camera_capture.json`, selected by `runtime.json` `input_source: "camera"`. Nothing in round 1 depends on it besides rejecting that config value.

## Assumptions

- Timestamps continue across series (frame 2 is at 0.2 s with the repo delta of 0.1 s); there is no per-series reset.
- `frame_id` and `capture_timestamp` never reset in loop mode.
- Images are read with `cv2.imread` (BGR) and passed to Ultralytics as numpy arrays.
- `configs/` at the project root and `output/<run_id>/<frame_id>.json` were chosen by the spec author and are open to change.
- `Results.to_json()` is an acceptable serialization of "raw Ultralytics output".
- `confidence_threshold` 0.4 (repo config; loader default 0.8), `warmup_iterations` 3, `queue_size` 2, and `metrics_interval_s` 5 are initial values.
- The pipeline entry point `python -m src.main` is a suggestion.

## Open questions

- The loader defaults for missing keys (`timestamp_between_consecutive_frames` 0.5, `model` `yolo26n.pt`, `confidence_threshold` 0.8, `half` true) differ from the repo config values (0.1, `yolo26s.pt`, 0.4, false). Should the loader defaults follow the repo configs?
- Should model weights stay committed as binaries in the project root (`yolo26s.pt`, `yolo26m.pt`), or move to Git LFS or a download step? `yolo26m.pt` is not used by any config.
- Should the raw `Results` be serialized with `Results.to_json()` only, or should the original tensors also be saved (for example with `torch.save`)?
- Confirm paths: `configs/` and `output/<run_id>/<frame_id>.json`.
