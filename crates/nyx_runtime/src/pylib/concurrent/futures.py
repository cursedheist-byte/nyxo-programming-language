"""`concurrent.futures`, futures and single-threaded executors.

A `Future` is a state machine and nothing more: it is pending, then running, then
either finished with a result, finished with an exception, or cancelled. Every
method on it is exact here, including `cancel`, `add_done_callback` and the
`result`/`exception` accessors that raise.

An executor is where this runtime differs from CPython. There is one thread of
control, so a submitted callable cannot run somewhere else: `submit` runs it
immediately and returns a future that is already finished. The observable
contract is preserved — `submit` returns a `Future`, `map` yields results in
argument order, the context manager waits, `shutdown` refuses later work — but
two calls do not overlap in time. That is a real difference and it is recorded as
a deviation rather than hidden, because a program that depends on parallelism for
throughput will be correct and slow rather than fast.
"""

FIRST_COMPLETED = "FIRST_COMPLETED"
FIRST_EXCEPTION = "FIRST_EXCEPTION"
ALL_COMPLETED = "ALL_COMPLETED"


class Error(Exception):
    """Base class for the errors this module raises."""


class CancelledError(Error):
    """Raised by `result` on a future that was cancelled."""


class TimeoutError(Error):
    """Raised by `result` or `wait` when the wait runs out."""


class InvalidStateError(Error):
    """Raised by `set_result`/`set_exception` on a finished future."""


class BrokenExecutor(Error):
    """Raised when an executor cannot accept more work."""


_PENDING = "PENDING"
_RUNNING = "RUNNING"
_CANCELLED = "CANCELLED"
_FINISHED = "FINISHED"


class Future:
    """The result of work that may not have happened yet."""

    def __init__(self):
        self._state = _PENDING
        self._result = None
        self._exception = None
        self._callbacks = []

    # -- inspection ---------------------------------------------------------

    def cancelled(self):
        return self._state == _CANCELLED

    def running(self):
        return self._state == _RUNNING

    def done(self):
        """Whether the future will not change again."""
        return self._state in (_CANCELLED, _FINISHED)

    # -- control ------------------------------------------------------------

    def cancel(self):
        """Cancel the work if it has not started.

        Returns whether the future is now cancelled. Work that is already
        running cannot be stopped, which is what CPython reports too.
        """
        if self._state in (_RUNNING, _FINISHED):
            return False
        if self._state == _CANCELLED:
            return True
        self._state = _CANCELLED
        self._run_callbacks()
        return True

    def set_running_or_notify_cancel(self):
        """Mark the future as running, or report that it was cancelled."""
        if self._state == _CANCELLED:
            return False
        if self._state == _PENDING:
            self._state = _RUNNING
            return True
        raise InvalidStateError(
            "the future is already running or finished, not pending"
        )

    def set_result(self, result):
        if self._state in (_CANCELLED, _FINISHED):
            raise InvalidStateError("the future is already done")
        self._result = result
        self._state = _FINISHED
        self._run_callbacks()

    def set_exception(self, exception):
        if self._state in (_CANCELLED, _FINISHED):
            raise InvalidStateError("the future is already done")
        self._exception = exception
        self._state = _FINISHED
        self._run_callbacks()

    # -- results ------------------------------------------------------------

    def result(self, timeout=None):
        """The value, the exception it raised, or `CancelledError`."""
        self._wait(timeout)
        if self._state == _CANCELLED:
            raise CancelledError()
        if self._exception is not None:
            raise self._exception
        return self._result

    def exception(self, timeout=None):
        """The exception the work raised, or `None` when it succeeded."""
        self._wait(timeout)
        if self._state == _CANCELLED:
            raise CancelledError()
        return self._exception

    def add_done_callback(self, fn):
        """Call `fn(self)` once the future is done, or at once if it already is."""
        if self.done():
            fn(self)
            return
        self._callbacks.append(fn)

    # -- internals ----------------------------------------------------------

    def _wait(self, timeout):
        # Nothing else can finish this future, so a pending one stays pending:
        # waiting for it would never end.
        if self._state == _PENDING or self._state == _RUNNING:
            if timeout is None:
                raise TimeoutError(
                    "the future is not done and no other thread can finish it"
                )
            raise TimeoutError()
        return None

    def _run_callbacks(self):
        pending = self._callbacks
        self._callbacks = []
        for fn in pending:
            fn(self)


def _finished_future(value, exception):
    """A future that is already done, which is what `submit` can return here."""
    future = Future()
    future._state = _RUNNING
    if exception is None:
        future.set_result(value)
    else:
        future.set_exception(exception)
    return future


# ---------------------------------------------------------------------------
# waiting
# ---------------------------------------------------------------------------


class _Waiter:
    """What `wait` returns: the futures in each state."""

    def __init__(self, done, not_done):
        self.done = done
        self.not_done = not_done

    def __iter__(self):
        return iter((self.done, self.not_done))

    def __len__(self):
        return 2

    def __getitem__(self, index):
        if index == 0:
            return self.done
        if index == 1:
            return self.not_done
        raise IndexError("tuple index out of range")

    def __repr__(self):
        return "DoneAndNotDoneFutures(done={" + repr(set(self.done)) + "}, not_done={" + repr(set(self.not_done)) + "})"


def wait(fs, timeout=None, return_when=ALL_COMPLETED):
    """Split `fs` into the futures that are done and the ones that are not."""
    futures = list(fs)
    if return_when not in (FIRST_COMPLETED, FIRST_EXCEPTION, ALL_COMPLETED):
        raise ValueError("invalid return_when value: " + repr(return_when))
    done = [f for f in futures if f.done()]
    not_done = [f for f in futures if not f.done()]
    if not_done and return_when == FIRST_COMPLETED:
        # Nothing is running that could finish a pending future, so the wait
        # ends with what is already done.
        return _Waiter(done, not_done)
    if not_done and return_when == FIRST_EXCEPTION:
        failed = [f for f in done if f._exception is not None]
        if failed:
            return _Waiter(done, not_done)
        return _Waiter(done, not_done)
    if not_done:
        if timeout is None:
            raise TimeoutError(
                "the futures are not done and no other thread can finish them"
            )
        raise TimeoutError()
    return _Waiter(done, not_done)


def as_completed(fs, timeout=None):
    """Yield each future as it finishes."""
    futures = list(fs)
    for future in futures:
        if future.done():
            yield future
    for future in futures:
        if not future.done():
            if timeout is None:
                raise TimeoutError(
                    "the futures are not done and no other thread can finish them"
                )
            raise TimeoutError()


def _result_or_cancel(future, timeout=None):
    try:
        return future.result(timeout)
    finally:
        future.cancel()


# ---------------------------------------------------------------------------
# executors
# ---------------------------------------------------------------------------


class Executor:
    """Runs submitted callables and reports them through a `Future`."""

    def __init__(self):
        self._shutdown = False
        self._broken = None

    def submit(self, fn, *args, **kwargs):
        """Run `fn(*args, **kwargs)` and return a future for its outcome."""
        raise NotImplementedError("submit is implemented by a subclass")

    def map(self, fn, *iterables, timeout=None, chunksize=1):
        """Apply `fn` to each column of `iterables`, in order."""
        futures = [self.submit(fn, *group) for group in zip(*iterables)]
        for future in futures:
            yield future.result(timeout)

    def shutdown(self, wait=True, cancel_futures=False):
        """Refuse further work, optionally calling off what is queued."""
        self._shutdown = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.shutdown(True)
        return False


class ThreadPoolExecutor(Executor):
    """An executor that runs each callable to completion as it is submitted.

    There is no thread pool: one thread of control runs the work. The interface
    and the results are the same, the overlap is not.
    """

    def __init__(self, max_workers=None, thread_name_prefix="",
                 initializer=None, initargs=()):
        Executor.__init__(self)
        if max_workers is None:
            max_workers = 1
        if max_workers <= 0:
            raise ValueError("max_workers must be greater than 0")
        self._max_workers = max_workers
        self._thread_name_prefix = thread_name_prefix
        self._initializer = initializer
        self._initargs = initargs
        if initializer is not None:
            initializer(*initargs)

    def submit(self, fn, *args, **kwargs):
        if self._shutdown:
            raise RuntimeError("cannot schedule new futures after shutdown")
        if self._initializer is not None:
            self._initializer(*self._initargs)
        try:
            value = fn(*args, **kwargs)
        except BaseException as exc:
            return _finished_future(None, exc)
        return _finished_future(value, None)


class ProcessPoolExecutor(Executor):
    """An executor that reports the same interface as the threaded one.

    A separate process is not something this runtime can create, so the work
    runs here. `submit` and `map` return the same objects with the same results.
    """

    def __init__(self, max_workers=None, mp_context=None,
                 initializer=None, initargs=(), max_tasks_per_child=None):
        Executor.__init__(self)
        if max_workers is None:
            max_workers = 1
        if max_workers <= 0:
            raise ValueError("max_workers must be greater than 0")
        self._max_workers = max_workers
        self._initializer = initializer
        self._initargs = initargs

    def submit(self, fn, *args, **kwargs):
        if self._shutdown:
            raise RuntimeError("cannot schedule new futures after shutdown")
        if self._initializer is not None:
            self._initializer(*self._initargs)
        try:
            value = fn(*args, **kwargs)
        except BaseException as exc:
            return _finished_future(None, exc)
        return _finished_future(value, None)
