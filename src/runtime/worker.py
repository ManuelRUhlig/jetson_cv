"""StageWorker: one thread that runs one stage function. Stage code has no thread or queue logic.

A worker with no in_queue is a source: it calls fn() until fn returns None.
A worker with no out_queue is a sink: its results are not queued.
"""

import queue
import threading
import time

from src.runtime.queues import SHUTDOWN, put_latest

POLL_S = 0.05  # how often a worker waiting on its input checks the stop event


class StageWorker:
    def __init__(self, name, fn, stop_event, in_queue=None, out_queue=None):
        self.name = name
        self._fn = fn
        self._stop = stop_event
        self._in = in_queue
        self._out = out_queue
        self.times = []  # seconds per fn call, monotonic clock; read by metrics later
        self.error = None
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)

    def _call(self, *args):
        t0 = time.monotonic()
        result = self._fn(*args)
        self.times.append(time.monotonic() - t0)
        return result

    def _run(self):
        try:
            while not self._stop.is_set():
                if self._in is None:
                    result = self._call()
                    if result is None:  # source has no more data
                        break
                else:
                    try:
                        item = self._in.get(timeout=POLL_S)
                    except queue.Empty:
                        continue
                    if item is SHUTDOWN:
                        break
                    result = self._call(item)
                if self._out is not None:
                    put_latest(self._out, result)
            if self._out is not None:
                put_latest(self._out, SHUTDOWN)
        except Exception as e:
            self.error = e
            self._stop.set()  # stop the other workers too
