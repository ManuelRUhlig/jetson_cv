"""Metrics: per-stage processing time, output FPS, end-to-end latency, and drops per queue.

All timing uses time.monotonic. Nothing is printed on the worker threads: a Reporter
thread prints on its own timer, and once more at stop.
"""

import math
import threading
import time


def summarize(samples):
    """Average and p95 (nearest rank) of a list of seconds. None when there are no samples."""
    if not samples:
        return None
    s = sorted(samples)
    rank = math.ceil(0.95 * len(s))
    return {"n": len(s), "avg": sum(s) / len(s), "p95": s[rank - 1]}


class LatencyTap:
    """Sink wrapper. Records capture-to-output latency after the sink returns, then passes on.

    It runs on the sink worker. The tap holds no print or log calls.
    """

    def __init__(self, sink, clock=time.monotonic):
        self._sink = sink
        self._clock = clock
        self.latencies = []  # seconds, one per delivered item

    def __call__(self, item):
        result = self._sink(item)
        self.latencies.append(self._clock() - item.ingest_time)
        return result


def _ms(s, label):
    if s is None:
        return f"{label}: no samples"
    return f"{label}: avg {s['avg'] * 1000:.2f} ms, p95 {s['p95'] * 1000:.2f} ms (n={s['n']})"


class Reporter:
    def __init__(self, pipeline, tap, interval_s, out=print, clock=time.monotonic):
        self._pipeline = pipeline
        self._tap = tap
        self._interval = interval_s
        self._out = out
        self._clock = clock
        self._done = threading.Event()
        self._thread = None
        self.reset()

    def reset(self):
        """Measure from now. Samples recorded before this call (e.g. warmup) are excluded."""
        self._worker_base = [len(w.times) for w in self._pipeline.workers]
        self._tap_base = len(self._tap.latencies)
        self._t0 = self._clock()

    def format_report(self):
        lines = []
        for w, base in zip(self._pipeline.workers, self._worker_base):
            lines.append(_ms(summarize(w.times[base:]), f"stage {w.name}"))
        elapsed = self._clock() - self._t0
        n = len(self._tap.latencies) - self._tap_base
        fps = n / elapsed if elapsed > 0 else 0.0
        lines.append(f"output fps: {fps:.2f} (n={n})")
        lines.append(_ms(summarize(self._tap.latencies[self._tap_base:]), "end-to-end"))
        for w, q in zip(self._pipeline.workers, self._pipeline.queues):
            lines.append(f"dropped after {w.name}: {q.dropped}")
        return "\n".join(lines)

    def start(self):
        self.reset()
        self._thread = threading.Thread(target=self._loop, name="reporter", daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._done.wait(self._interval):
            self._out(self.format_report())

    def stop(self):
        """Stop the timer and print the final report."""
        self._done.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._out("final\n" + self.format_report())
