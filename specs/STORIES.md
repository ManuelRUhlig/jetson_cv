# Tasks: CV Perception Pipeline POC, Round 1 (Dummy Stereo Input)

Source spec: `dummy-stereo-image-pipeline.md` (same folder). FR-n and AC-n refer to its functional requirements and acceptance criteria (numbered in the order listed there).

## Status values

| Status | Meaning |
| --- | --- |
| Open | Not started |
| In progress | A worker or person is working on it |
| In review | Implemented, waiting for review or PR merge |
| Blocked | Cannot continue, reason noted in the story |
| Done | Merged, and its acceptance criteria pass |

## Overview

| ID | Story | Depends on | Status |
| --- | --- | --- | --- |
| PIPE-1 | Spec for round 1 | none | Done |
| PIPE-2 | Config loading and validation | none | Done |
| PIPE-3 | Data types: Frame, Detections, Tracks | none | Done |
| PIPE-4 | Dummy capture: order and timestamps | PIPE-2, PIPE-3 | Done |
| PIPE-5 | Dummy capture: stop, loop, and input validation | PIPE-4 | Done |
| PIPE-6 | Preprocessing pass-through | PIPE-2, PIPE-3 | Done |
| PIPE-7 | Object detection on one selected image | PIPE-2, PIPE-3 | Done |
| PIPE-8 | Placeholder tracker | PIPE-2, PIPE-3 | Done |
| PIPE-9 | Bounded queues with drop-oldest | none | Done |
| PIPE-10 | Stage worker and pipeline runner | PIPE-9, PIPE-3 | Done |
| PIPE-11 | Clean shutdown on Ctrl+C | PIPE-10 | Done |
| PIPE-12 | JSON output sink | PIPE-3, PIPE-10 | Done |
| PIPE-13 | Metrics and timing report | PIPE-10 | Done |
| PIPE-14 | Entry point `src/main.py` | PIPE-4 to PIPE-13 | Done |
| PIPE-15 | Repository setup | none | Done |
| PIPE-16 | Test suite and stub detector | PIPE-4 to PIPE-14 | Done |

## Stories

### PIPE-1: Spec for round 1

- **Status:** Done
- **Story:** As the owner, I want a clear spec for the dummy stereo pipeline so that a coding agent can implement it without guessing.
- **Done when:** `dummy-stereo-image-pipeline.md` is accepted. The confidence default 0.8 (later tuned to 0.4 in `configs/obj_detect.json`), `Results.to_json()` output, and the `configs/` and `output/` paths are accepted as written.

### PIPE-2: Config loading and validation

- **Status:** Done
- **Story:** As a developer, I want one JSON config file per stage plus one for the runtime so that each stage is configured on its own and invalid settings are caught before the pipeline starts.
- **Covers:** FR-1, FR-2, FR-12
- **Acceptance:**
  - `configs/runtime.json`, `dummy_capture.json`, `camera_capture.json`, `preprocessing.json`, `obj_detect.json`, `obj_track.json` exist with the defaults from the spec.
  - Each config is loaded and passed only to its own component.
  - A missing `model` defaults to `"yolo26n.pt"` and a missing `image_side` to `"right"` (AC-5). The repo `obj_detect.json` sets `model: "yolo26s.pt"`.
  - `dummy_capture.json`, `preprocessing.json`, `obj_detect.json`, and `obj_track.json` accept `wait_ms`: a finite number of 0 or more, booleans rejected, missing key defaults to 0. Repo values: 100, 0, 0, 0. `runtime.json` has no `wait_ms` (AC-14).
  - `input_source: "camera"` fails with "camera input is not implemented" (AC-8).
  - Unknown keys, wrong types, and out-of-range values fail before any thread starts and name the file and the key (AC-9).
  - `camera_capture.json` is not read or validated in round 1.

### PIPE-3: Data types

- **Status:** Done
- **Story:** As a developer, I want `Frame`, `Detections`, and `Tracks` types so that frame IDs and timestamps stay attached to every result.
- **Covers:** FR-9 (data part)
- **Acceptance:**
  - `Frame` has `frame_id`, `capture_timestamp`, `series_id`, `frame_suffix`, `image_left`, `image_right`, and a monotonic `ingest_time`.
  - `Detections` has the frame fields, `image_side`, `model`, and the unmodified `ultralytics` `Results` object as `model_result`.
  - `Tracks` has the frame fields and the forwarded `Detections`.

### PIPE-4: Dummy capture: order and timestamps

- **Status:** Done
- **Story:** As a developer, I want `DummyCapture` to read the stereo images from `data/dummy_data` with relative timestamps so that the pipeline has input without a camera.
- **Covers:** FR-3, FR-4
- **Acceptance:**
  - Frames come in this order: series ascending, `_10` before `_11`, 10 frames in total.
  - The first `capture_timestamp` is 0.0. Each next one adds `timestamp_between_consecutive_frames` (repo config 0.1, loader default 0.5), including across series. The repo config gives `0.0, 0.1, ..., 0.9`; the loader default gives `0.0, 0.5, ..., 4.5` (AC-2). A delta of 1.0 gives `0.0, 1.0, ..., 9.0` (AC-3).
  - Left and right images are loaded for each frame from `image_2_left` and `image_3_right`.
  - `read()` is testable without threads or queues.

### PIPE-5: Dummy capture: stop, loop, and input validation

- **Status:** Done
- **Story:** As a developer, I want the dummy capture to either stop at the end of the data or loop so that I can run short and long test runs.
- **Covers:** FR-5, FR-6
- **Acceptance:**
  - With `end_behavior: "stop"` (default), `read()` returns `None` after frame 9 and the pipeline shuts down cleanly.
  - With `"loop"`, capture restarts at the first frame. `frame_id` and `capture_timestamp` keep increasing without reset (AC-6).
  - A missing or unreadable expected image, or an unexpected image file in either folder, fails at startup and names the path (AC-7).

### PIPE-6: Preprocessing pass-through

- **Status:** Done
- **Story:** As a developer, I want a preprocessing stage that does nothing by default so that the stage exists and can be extended later.
- **Covers:** FR-7
- **Acceptance:**
  - With `frame_size: null` and `crop: false`, `process(frame)` returns the identical frame object (AC-10).
  - `frame_size` accepts `null` or `[width, height]` positive integers.

### PIPE-7: Object detection on one selected image

- **Status:** Done
- **Story:** As a developer, I want the detector to run YOLO on either the left or the right image so that I can compare cameras by changing one config value.
- **Covers:** FR-8, FR-9
- **Acceptance:**
  - Inference runs once per frame on the image selected by `image_side` and never on the other image (AC-4).
  - `Detections.model_result` is the unmodified `Results` object returned by Ultralytics.
  - Warmup runs `warmup_iterations` times before measurements. If half precision is not supported, the detector falls back to full precision and logs one warning at startup.
  - A model that fails to load or warm up fails before capture starts.

### PIPE-8: Placeholder tracker

- **Status:** Done
- **Story:** As a developer, I want a tracker stage that forwards detections so that the pipeline shape is complete and a real tracker can replace it later.
- **Covers:** FR-10
- **Acceptance:**
  - `Tracker.update(detections)` returns `Tracks` containing the same `Detections`.
  - `obj_track.json` is `{"wait_ms": 0}`; `wait_ms` is its only key and unknown keys are rejected.

### PIPE-9: Bounded queues with drop-oldest

- **Status:** Done
- **Story:** As a developer, I want bounded queues that drop the oldest pending frame so that latency does not build up and capture never blocks.
- **Covers:** FR-13
- **Acceptance:**
  - `put_latest(queue, item)` discards the oldest pending item when the queue is full and inserts the newest.
  - `queue_size` is 1 or 2 and queue length never exceeds it (AC-11).
  - Shutdown sentinels are never discarded as ordinary frames.
  - Queue operations and dropped-frame counts are thread-safe.

### PIPE-10: Stage worker and pipeline runner

- **Status:** Done
- **Story:** As a developer, I want a generic worker and a pipeline class so that stages run concurrently without containing thread or queue logic.
- **Covers:** FR-5 (shutdown at end of data), FR-13
- **Acceptance:**
  - `StageWorker` owns one thread, reads from the input queue, calls the stage, and writes to the output queue. The capture worker has no input queue.
  - Stage classes contain no threading or queue code and can be tested alone (AC-12).
  - `Pipeline` builds the workers, connects the queues, starts them, and stops and joins them.
  - When capture returns `None`, the sentinel travels downstream and all workers exit.

### PIPE-11: Clean shutdown on Ctrl+C

- **Status:** Done
- **Story:** As a user, I want Ctrl+C to stop the pipeline cleanly so that no thread hangs and no resource leaks.
- **Covers:** FR-14
- **Acceptance:**
  - A stop event or Ctrl+C stops and joins all workers, including when queues are full and when a capture read is pending.
  - Capture resources are released.
  - Files already written stay in place.

### PIPE-12: JSON output sink

- **Status:** Done
- **Story:** As a user, I want the raw detection output written to JSON files so that I can inspect the results of each frame.
- **Covers:** FR-11
- **Acceptance:**
  - One file per frame at `output/<run_id>/<frame_id as 6 digits>.json`. `run_id` is the UTC start time `YYYYMMDDTHHMMSSZ`. Earlier runs are never overwritten.
  - File content has `frame_id`, `series_id`, `frame_suffix`, `capture_timestamp`, `image_side`, `model`, and `results` (parsed from `Results.to_json()`, an empty list if nothing is detected).
  - With a fast stub detector, 10 files exist with `frame_id` 0 to 9. With a real model, up to 10 files exist and ids are unique and increasing (AC-1).
  - The output directory is checked as writable at startup. A write failure stops the pipeline cleanly.
  - Writing happens on the last worker thread, not in a stage class.

### PIPE-13: Metrics and timing report

- **Status:** Done
- **Story:** As a developer, I want per-stage timing, FPS, and latency numbers so that optimization decisions use data.
- **Covers:** FR-15
- **Acceptance:**
  - Average and p95 processing time per stage, output FPS, and end-to-end latency (from `ingest_time`) are printed every `metrics_interval_s` and once at shutdown (AC-13).
  - Warmup is excluded.
  - Nothing is printed or logged inside the hot loop.
  - All timing uses a monotonic clock.

### PIPE-14: Entry point

- **Status:** Done
- **Story:** As a user, I want one command to run the pipeline so that I can start a run without writing code.
- **Covers:** FR-1, FR-3 to FR-15 (integration)
- **Acceptance:**
  - `python -m src.main` loads all configs, builds the stages, runs the pipeline, and exits with code 0 after a `stop` run (AC-1).
  - Swapping the detector or tracker needs a change to one line in `main.py`.

### PIPE-15: Repository setup

- **Status:** Done
- **Story:** As a developer, I want the folders and ignore rules in place so that generated files do not enter git.
- **Acceptance:**
  - `output/` is listed in `.gitignore`.
  - `src/stages/`, `src/runtime/`, and `configs/` exist with the layout from the spec.
  - `requirements.txt` needs no new packages (`opencv-python`, `ultralytics`, `numpy`, and `torch` are already listed). Any addition is noted in the PR.

### PIPE-16: Test suite and stub detector

- **Status:** Done
- **Story:** As a developer, I want focused tests that run without real YOLO inference so that tests are fast and repeatable.
- **Acceptance:**
  - A fast stub detector (returns immediately) exists for tests. Exact 10-file assertions use only this stub and set `wait_ms` to 0 in every stage config.
  - Unit tests cover: config defaults and validation; `DummyCapture` order, timestamps, `stop`, `loop`, missing, unreadable, and extra files; preprocessor pass-through; left and right selection; tracker pass-through; `put_latest` and sentinel handling; JSON writer path and content.
  - Integration tests cover: the full pipeline with the stub in `stop` and `loop` mode, and shutdown with no hanging threads.
  - An optional real-model smoke test is marked separately.

## Out of scope for round 1

- `CameraCapture` and live camera input.
- Real tracking, depth estimation, collision-time estimation, and braking control.
- Multiprocessing, TensorRT or ONNX export, batching, and multi-camera support.
