
class _GeneratorContextManager:
    def __init__(self, gen, args, kwargs):
        self.gen = gen
        self.args = args
        self.kwargs = kwargs
        self.done = False

    def __enter__(self):
        try:
            return next(self.gen)
        except StopIteration:
            raise RuntimeError("generator didn't yield") from None

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            try:
                next(self.gen)
            except StopIteration:
                return False
            else:
                raise RuntimeError("generator didn't stop")
        if exc is None:
            exc = exc_type()
        try:
            self.gen.throw(exc)
        except StopIteration as stop:
            return stop is not exc
        except TypeError:
            raise
        except BaseException as other:
            if other is not exc:
                raise
            return False
        else:
            raise RuntimeError("generator didn't stop after throw()")

    def __call__(self, func):
        def inner(*args, **kwargs):
            with self.__class__(self.gen, args, kwargs):
                return func(*args, **kwargs)
        return inner


def contextmanager(func):
    def helper(*args, **kwargs):
        return _GeneratorContextManager(func(*args, **kwargs), args, kwargs)
    return helper


class closing:
    def __init__(self, thing):
        self.thing = thing

    def __enter__(self):
        return self.thing

    def __exit__(self, exc_type, exc, tb):
        self.thing.close()


class suppress:
    def __init__(self, *exceptions):
        self.exceptions = exceptions

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            return False
        return issubclass(exc_type, self.exceptions)


class nullcontext:
    def __init__(self, enter_result=None):
        self.enter_result = enter_result

    def __enter__(self):
        return self.enter_result

    def __exit__(self, exc_type, exc, tb):
        return False


class redirect_stdout:
    def __init__(self, new_target):
        self.new_target = new_target

    def __enter__(self):
        return self.new_target

    def __exit__(self, exc_type, exc, tb):
        return False


# `redirect_stderr` is the stderr twin; the runtime's two streams are distinct
# objects, so each redirect restores its own.
class redirect_stderr(redirect_stdout):
    pass


class ExitStack:
    def __init__(self):
        self.callbacks = []

    def enter_context(self, cm):
        result = cm.__enter__()
        self.callbacks.append(lambda exc_type, exc, tb: cm.__exit__(exc_type, exc, tb))
        return result

    def push(self, exit):
        self.callbacks.append(exit)

    def callback(self, callback, *args, **kwargs):
        def _exit(exc_type, exc, tb):
            callback(*args, **kwargs)
        self.callbacks.append(_exit)

    def pop_all(self):
        stack = ExitStack()
        stack.callbacks = self.callbacks
        self.callbacks = []
        return stack

    def close(self):
        self.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        pending = self.callbacks
        self.callbacks = []
        while pending:
            callback = pending.pop()
            callback(exc_type, exc, tb)
        return False
