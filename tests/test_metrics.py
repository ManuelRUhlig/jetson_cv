from types import SimpleNamespace

import pytest

from src.runtime.metrics import LatencyTap, Reporter, summarize
from src.runtime.queues import BoundedQueue, put_latest


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def fake_pipeline(names, times_by_name, queues):
    workers = [SimpleNamespace(name=n, times=list(times_by_name.get(n, []))) for n in names]
    return SimpleNamespace(workers=workers, queues=queues)


def test_summarize_average_and_p95_on_fixed_samples():
    assert summarize([0.1, 0.2, 0.3, 0.4]) == {"n": 4, "avg": pytest.approx(0.25), "p95": 0.4}
    twenty = [float(i) for i in range(1, 21)]
    assert summarize(twenty) == {"n": 20, "avg": pytest.approx(10.5), "p95": 19.0}
    assert summarize([0.7]) == {"n": 1, "avg": 0.7, "p95": 0.7}
    assert summarize([]) is None


def test_warmup_samples_are_excluded():
    capture = SimpleNamespace(name="capture", times=[100.0, 100.0])  # warmup-like calls already recorded
    pipeline = SimpleNamespace(workers=[capture], queues=[])
    tap = LatencyTap(lambda item: None)
    reporter = Reporter(pipeline, tap, 1, out=lambda s: None, clock=FakeClock())
    capture.times.extend([0.001, 0.002, 0.003])
    assert "stage capture: avg 2.00 ms, p95 3.00 ms (n=3)" in reporter.format_report()


def test_fps_and_end_to_end_latency_from_ingest_time():
    clock = FakeClock(0.0)
    capture = SimpleNamespace(name="capture", times=[])
    pipeline = SimpleNamespace(workers=[capture], queues=[])
    tap = LatencyTap(lambda item: None, clock=clock)
    reporter = Reporter(pipeline, tap, 1, out=lambda s: None, clock=clock)

    clock.t = 10.0
    tap(SimpleNamespace(ingest_time=9.5))  # latency 0.5 s
    tap(SimpleNamespace(ingest_time=9.0))  # latency 1.0 s
    clock.t = 20.0  # 2 outputs in 20 s

    report = reporter.format_report()
    assert "output fps: 0.10 (n=2)" in report
    assert "end-to-end: avg 750.00 ms, p95 1000.00 ms (n=2)" in report


def test_drops_are_reported_per_queue():
    capture_q, detect_q = BoundedQueue(1), BoundedQueue(1)
    for x in (1, 2, 3):
        put_latest(capture_q, x)  # drops 2
    put_latest(detect_q, 1)  # drops 0
    pipeline = fake_pipeline(["capture", "detect"], {}, [capture_q, detect_q])
    tap = LatencyTap(lambda item: None)
    report = Reporter(pipeline, tap, 1, out=lambda s: None, clock=FakeClock()).format_report()
    assert "dropped after capture: 2" in report
    assert "dropped after detect: 0" in report


def test_no_samples_is_reported_plainly():
    pipeline = fake_pipeline(["capture"], {}, [])
    report = Reporter(pipeline, LatencyTap(lambda i: None), 1, out=lambda s: None).format_report()
    assert "stage capture: no samples" in report
    assert "end-to-end: no samples" in report


def test_stop_prints_a_final_report():
    printed = []
    pipeline = fake_pipeline(["capture"], {}, [])
    reporter = Reporter(pipeline, LatencyTap(lambda i: None), 0.01, out=printed.append)
    reporter.start()
    reporter.stop()
    assert printed and printed[-1].startswith("final\n")
