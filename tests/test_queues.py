import queue
import threading
import time

import pytest

from src.runtime.queues import SHUTDOWN, BoundedQueue, put_latest


def drain(q):
    out = []
    while len(q):
        out.append(q.get(timeout=0))
    return out


def test_size_must_be_one_or_two():
    for bad in (0, 3, True, "2"):
        with pytest.raises(ValueError):
            BoundedQueue(bad)
    BoundedQueue(1)
    BoundedQueue(2)


def test_full_queue_drops_oldest_and_keeps_newest():
    q = BoundedQueue(2)
    for x in (1, 2, 3):
        put_latest(q, x)
    assert len(q) == 2
    assert drain(q) == [2, 3]
    assert q.dropped == 1


def test_drop_counts_are_per_queue():
    a, b = BoundedQueue(1), BoundedQueue(1)
    put_latest(a, 1)
    put_latest(a, 2)
    put_latest(a, 3)
    put_latest(b, 1)
    assert (a.dropped, b.dropped) == (2, 0)


def test_size_one_keeps_only_newest():
    q = BoundedQueue(1)
    put_latest(q, "a")
    put_latest(q, "b")
    assert drain(q) == ["b"]


def test_shutdown_sentinel_is_never_dropped():
    q = BoundedQueue(2)
    put_latest(q, 1)
    put_latest(q, 2)
    put_latest(q, SHUTDOWN)  # full: drops 1, keeps 2 and the sentinel
    assert drain(q) == [2, SHUTDOWN]


def test_queue_of_only_sentinels_cannot_make_room():
    q = BoundedQueue(1)
    put_latest(q, SHUTDOWN)
    with pytest.raises(RuntimeError):
        put_latest(q, 1)


def test_get_times_out_when_empty():
    with pytest.raises(queue.Empty):
        BoundedQueue(1).get(timeout=0.01)


def test_threaded_producer_and_slow_consumer_account_for_every_item():
    q = BoundedQueue(1)
    n = 500
    received = []

    def consume():
        while True:
            item = q.get(timeout=5)
            if item is SHUTDOWN:
                return
            received.append(item)
            time.sleep(0.0002)  # slower than the producer, so drops happen

    t = threading.Thread(target=consume)
    t.start()
    for i in range(n):
        put_latest(q, i)
        assert len(q) <= 1
    put_latest(q, SHUTDOWN)
    t.join(timeout=10)

    assert not t.is_alive()
    assert received == sorted(received)
    assert len(received) + q.dropped == n
