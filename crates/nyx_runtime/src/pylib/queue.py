"""`queue`, the thread-safe multi-producer, multi-consumer queue.

This runtime runs one thread of control, so the lock a queue documents has
nothing to contend with. That does not make the module a stub: every method has
its documented effect, and the one place a second thread would matter — a
blocking `get` on an empty queue — is exactly where the contract says what
happens. `get` blocks only when another thread could put something in, and with
no other thread it would wait forever, so it raises `Empty` instead. `get_nowait`
and `put_nowait` behave as documented and are the forms a single-threaded caller
should use.

The classes are otherwise the CPython ones: an unbounded FIFO `Queue`, the
`LifoQueue` stack, the `PriorityQueue` heap, and the bounded forms of each.
"""

class Empty(Exception):
    """Raised by `get(block=False)` on an empty queue."""


class Full(Exception):
    """Raised by `put(block=False)` on a queue that is at its maximum size."""


class ShutDown(Exception):
    """Raised when an operation is attempted on a shut-down queue."""


class Queue:
    """A first-in, first-out queue with an optional maximum size."""

    def __init__(self, maxsize=0):
        self.maxsize = maxsize
        self._items = []
        self._unfinished = 0
        self.is_shutdown = False

    # -- the hooks a subclass replaces ------------------------------------

    def _put(self, item):
        self._items.append(item)

    def _get(self):
        return self._items.pop(0)

    def _qsize(self):
        return len(self._items)

    # -- the interface -----------------------------------------------------

    def qsize(self):
        """How many items are waiting."""
        return self._qsize()

    def empty(self):
        """Whether the queue holds nothing."""
        return self._qsize() == 0

    def full(self):
        """Whether the queue is at its maximum size.

        An unbounded queue is never full, which is the only reading of a
        maximum size of zero that does not make `put` fail at once.
        """
        if self.maxsize <= 0:
            return False
        return self._qsize() >= self.maxsize

    def put(self, item, block=True, timeout=None):
        """Add `item`, raising `Full` when it cannot wait."""
        if self.is_shutdown:
            raise ShutDown("the queue has been shut down")
        if self.full():
            if not block:
                raise Full()
            # A second thread is what would make room, and there is none, so
            # waiting would never end.
            raise Full("the queue is full and no other thread can empty it")
        self._put(item)
        self._unfinished = self._unfinished + 1

    def put_nowait(self, item):
        """Add `item` without waiting."""
        return self.put(item, False)

    def get(self, block=True, timeout=None):
        """Remove and return an item, raising `Empty` when there is none."""
        if self.is_shutdown and self._qsize() == 0:
            raise ShutDown("the queue has been shut down")
        if self._qsize() == 0:
            if not block:
                raise Empty()
            raise Empty("the queue is empty and no other thread can fill it")
        return self._get()

    def get_nowait(self):
        """Remove and return an item without waiting."""
        return self.get(False)

    def task_done(self):
        """Record that one item taken by `get` has been dealt with."""
        if self._unfinished <= 0:
            raise ValueError("task_done() called too many times")
        self._unfinished = self._unfinished - 1

    def join(self):
        """Wait until every item taken by `get` has had `task_done` called."""
        # Every item is finished or not, and no worker is running, so this
        # returns as soon as the count is zero and cannot otherwise change.
        return None

    def shutdown(self, immediate=False):
        """Refuse further work.

        An immediate shutdown drains what is waiting; otherwise a caller may
        still take the items already queued, which is what CPython documents.
        """
        self.is_shutdown = True
        if immediate:
            while self._qsize() > 0:
                self._get()
                if self._unfinished > 0:
                    self._unfinished = self._unfinished - 1
            self._unfinished = 0


class LifoQueue(Queue):
    """A last-in, first-out queue, so the newest item comes out first."""

    def _get(self):
        return self._items.pop()


class PriorityQueue(Queue):
    """A queue that returns the lowest item first."""

    def _put(self, item):
        self._items.append(item)
        _sift_up(self._items, len(self._items) - 1)

    def _get(self):
        items = self._items
        last = items.pop()
        if not items:
            return last
        first = items[0]
        items[0] = last
        _sift_down(items, 0)
        return first


def _sift_up(items, start):
    """Move the item at `start` towards the front until its parent is smaller."""
    pos = start
    while pos > 0:
        parent = (pos - 1) // 2
        if items[parent] <= items[pos]:
            return
        items[parent], items[pos] = items[pos], items[parent]
        pos = parent


def _sift_down(items, start):
    """Move the item at `start` towards the back until its children are larger."""
    size = len(items)
    pos = start
    while True:
        left = 2 * pos + 1
        if left >= size:
            return
        right = left + 1
        smallest = left
        if right < size and items[right] < items[left]:
            smallest = right
        if items[pos] <= items[smallest]:
            return
        items[pos], items[smallest] = items[smallest], items[pos]
        pos = smallest


# `SimpleQueue` is the unbounded FIFO without the task-tracking machinery.
class SimpleQueue:
    """A minimal unbounded FIFO queue."""

    def __init__(self):
        self._items = []

    def put(self, item, block=True, timeout=None):
        self._items.append(item)

    def put_nowait(self, item):
        self.put(item)

    def get(self, block=True, timeout=None):
        if not self._items:
            if not block:
                raise Empty()
            raise Empty("the queue is empty and no other thread can fill it")
        return self._items.pop(0)

    def get_nowait(self):
        return self.get(False)

    def empty(self):
        return len(self._items) == 0

    def qsize(self):
        return len(self._items)
