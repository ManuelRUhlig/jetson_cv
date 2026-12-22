"""Pipeline: builds the stage workers, connects them with bounded queues, starts and stops them.

Stage functions are plain callables. The last stage is the sink: its results are not queued.
"""

import signal
import threading
import time

from src.runtime.queues import BoundedQueue
from src.runtime.worker import StageWorker


class Pipeline:
    def __init__(self, source, stages, queue_size, stop_event=None, close_source=None):
        """source and stages are (name, fn) pairs. The source fn returns None when data ends.

        close_source (e.g. capture.close) is called on stop so a blocked source read returns.
        """
        self.stop_event = stop_event or threading.Event()
        self._close_source = close_source
        steps = [source] + list(stages)
        queues = [BoundedQueue(queue_size) for _ in steps[:-1]]
        self.queues = queues  # queues[i] carries the output of workers[i]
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
        stopped_for_failure = False
        for w in self.workers:
            while w.thread.is_alive():
                if not stopped_for_failure and any(x.error is not None for x in self.workers):
                    # A failed stage stops the rest, including one blocked in a read.
                    self.request_stop()
                    stopped_for_failure = True
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"stage {w.name!r} did not exit within {timeout}s")
                w.thread.join(min(left, 0.05))
        for w in self.workers:
            if w.error is not None:
                raise RuntimeError(f"stage {w.name!r} failed: {w.error}") from w.error

    def request_stop(self):
        """Set the stop event and close the source. Does not wait; safe in a signal handler."""
        self.stop_event.set()
        if self._close_source is not None:
            self._close_source()

    def stop(self, timeout):
        self.request_stop()
        self.join(timeout)

    def install_sigint_handler(self):
        """Ctrl+C requests a stop. Call from the main thread."""
        signal.signal(signal.SIGINT, lambda signum, frame: self.request_stop())
