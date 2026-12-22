"""Bounded queues with drop-oldest, for the pipeline stages.

put_latest never blocks: when the queue is full it drops the oldest ordinary item
and inserts the new one. SHUTDOWN is never dropped. Each queue counts its own drops.
"""

import queue
import threading
from collections import deque

SHUTDOWN = object()  # end-of-stream sentinel; put_latest never drops it


class BoundedQueue:
    def __init__(self, size):
        if type(size) is not int or size not in (1, 2):
            raise ValueError(f"queue_size must be 1 or 2, got {size!r}")
        self.size = size
        self._items = deque()
        self._cond = threading.Condition()
        self._dropped = 0

    def get(self, timeout=None):
        """Return the oldest item. Raises queue.Empty if none arrives within timeout."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._items, timeout):
                raise queue.Empty
            return self._items.popleft()

    def __len__(self):
        with self._cond:
            return len(self._items)

    @property
    def dropped(self):
        """Items this queue has dropped in put_latest so far."""
        with self._cond:
            return self._dropped


def put_latest(q, item):
    """Insert item. If q is full, drop the oldest item that is not SHUTDOWN."""
    with q._cond:
        if len(q._items) >= q.size:
            for i, old in enumerate(q._items):
                if old is not SHUTDOWN:
                    del q._items[i]
                    q._dropped += 1
                    break
            else:
                raise RuntimeError("queue is full of shutdown sentinels; nothing to drop")
        q._items.append(item)
        q._cond.notify()
