"""Pipeline: builds the stage workers, connects them with bounded queues, starts and stops them.

Stage functions are plain callables. The last stage is the sink: its results are not queued.
"""

import threading
import time

from src.runtime.queues import BoundedQueue
from src.runtime.worker import StageWorker


class Pipeline:
    def __init__(self, source, stages, queue_size, stop_event=None):
        """source and stages are (name, fn) pairs. The source fn returns None when data ends."""
        self.stop_event = stop_event or threading.Event()
        steps = [source] + list(stages)
        queues = [BoundedQueue(queue_size) for _ in steps[:-1]]
        self.workers = [
            StageWorker(
                name,
                fn,
                self.stop_event,
                in_queue=queues[i - 1] if i > 0 else None,
                out_queue=queues[i] if i < len(queues) else None,
            )
            for i, (name, fn) in enumerate(steps)
        ]

    def start(self):
        for w in self.workers:
            w.thread.start()

    def join(self, timeout):
        """Wait for all workers to exit. Raises TimeoutError or RuntimeError (a stage failed)."""
        deadline = time.monotonic() + timeout
        for w in self.workers:
            w.thread.join(max(0.0, deadline - time.monotonic()))
            if w.thread.is_alive():
                raise TimeoutError(f"stage {w.name!r} did not exit within {timeout}s")
        for w in self.workers:
            if w.error is not None:
                raise RuntimeError(f"stage {w.name!r} failed: {w.error}") from w.error

    def stop(self, timeout):
        self.stop_event.set()
        self.join(timeout)
