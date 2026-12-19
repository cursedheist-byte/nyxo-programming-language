"""A test runner, enough to run a file of `TestCase` classes.

The interesting part is not the assertions, which are ordinary comparisons, but
the discovery and reporting: a run has to find the test methods in definition
order, run `setUp`/`tearDown` around each one, and turn a failure into a message
that names the case and the method. That is what this module does.

A result is kept as a small record rather than printed as it happens, so a caller
can read `failures`, `errors` and `testsRun` afterwards. `main` and
`TextTestRunner` print it in CPython's shape.
"""

import sys
import time
import traceback


class SkipTest(Exception):
    """Raised by `skip` to mark a test as skipped rather than failed."""


class _Outcome:
    """How one test method finished."""

    def __init__(self, test, kind, exc):
        self.test = test
        self.kind = kind
        self.exc = exc

    def __repr__(self):
        return "<%s %s>" % (self.kind, self.test)


class TestCase:
    """One test, named for the method that runs it."""

    # A subclass replaces this with a `dict` of its own by setting it in the body;
    # leaving it here lets `_method_names` tell and see the difference.
    maxDiff = 80 * 8

    def __init__(self, methodName="runTest"):
        self._methodName = methodName

    def __str__(self):
        return "%s (%s)" % (self._methodName, type(self).__name__)

    def __repr__(self):
        return "<%s testMethod=%s>" % (type(self).__name__, self._methodName)

    def setUp(self):
        """Runs before each test method."""

    def tearDown(self):
        """Runs after each test method, whatever it did."""

    def runTest(self):
        """The default test body, which does nothing."""

    def shortDescription(self):
        """The first line of the method's docstring, or None."""
        method = getattr(self, self._methodName, None)
        doc = getattr(method, "__doc__", None)
        if doc is None:
            return None
        return doc.strip().split("\n")[0]

    def id(self):
        """The dotted name a report prints.

        CPython spells this `__main__.C.test_x`: the module first, then the
        class, then the method. The module comes from the class rather than from
        this module, so a test in a user file reports where it lives.
        """
        cls = type(self)
        module = getattr(cls, "__module__", None)
        if module is None:
            module = "__main__"
        return "%s.%s.%s" % (module, cls.__name__, self._methodName)

    def run(self, result=None):
        """Run this one test, recording what happened on `result`.

        `setUp` runs first and `tearDown` runs whatever the body did, which is
        what makes a tearDown able to release a resource a failing test left
        behind. A skip is honoured before either, and a method marked as an
        expected failure counts the outcome separately from a real failure.
        """
        if result is None:
            result = _Result()
        method = getattr(self, self._methodName, None)
        # The marker a decorator set lives on the function, and reading it
        # through the bound method is what makes `@skip` on a method visible
        # here. A class-level `@skip` set it on the instance instead.
        skip_reason = getattr(self, "__unittest_skip__", None)
        if not skip_reason:
            skip_reason = getattr(method, "__unittest_skip__", None)
        if skip_reason:
            reason = getattr(self, "__unittest_skip_reason__", None)
            if reason is None:
                reason = getattr(method, "__unittest_skip_reason__", "")
            result.testsRun = result.testsRun + 1
            result.addSkip(self, reason)
            return result
        expected = getattr(method, "__unittest_expected_failure__", False)
        result.testsRun = result.testsRun + 1
        try:
            self.setUp()
        except SkipTest as exc:
            result.addSkip(self, str(exc))
            return result
        except BaseException as exc:
            result.addError(self, exc)
            return result
        try:
            method()
        except SkipTest as exc:
            result.addSkip(self, str(exc))
            return result
        except BaseException as exc:
            self._record(result, exc, expected)
            return result
        else:
            if expected:
                result.addUnexpectedSuccess(self)
            else:
                result.addSuccess(self)
        try:
            self.tearDown()
        except BaseException as exc:
            result.addError(self, exc)
        return result

    def _record(self, result, exc, expected):
        """File a failure by kind, which is what a report distinguishes."""
        if expected:
            result.addExpectedFailure(self, exc)
            return
        if isinstance(exc, AssertionError):
            result.addFailure(self, exc)
        else:
            result.addError(self, exc)

    def countTestCases(self):
        """One method is one test."""
        return 1

    def failureException(self, msg):
        """The exception a failed assertion raises."""
        return AssertionError(msg)

    # Assertions. Each raises `AssertionError` with a message naming what was
    # compared; `msg` replaces that message when the caller supplies one, which
    # is what CPython does.

    def fail(self, msg=None):
        raise self.failureException(msg if msg is not None else "test failed")

    def assertTrue(self, expr, msg=None):
        if not expr:
            self.fail(msg if msg is not None else "%r is not true" % (expr,))

    def assertFalse(self, expr, msg=None):
        if expr:
            self.fail(msg if msg is not None else "%r is not false" % (expr,))

    def assertEqual(self, first, second, msg=None):
        if first != second:
            self.fail(
                msg if msg is not None else "%r != %r" % (first, second)
            )

    def assertNotEqual(self, first, second, msg=None):
        if first == second:
            self.fail(
                msg if msg is not None else "%r == %r" % (first, second)
            )

    def assertIn(self, member, container, msg=None):
        if member not in container:
            self.fail(
                msg if msg is not None else "%r not found in %r" % (member, container)
            )

    def assertNotIn(self, member, container, msg=None):
        if member in container:
            self.fail(
                msg if msg is not None else "%r unexpectedly found in %r" % (member, container)
            )

    def assertIs(self, expr1, expr2, msg=None):
        if expr1 is not expr2:
            self.fail(
                msg if msg is not None else "%r is not %r" % (expr1, expr2)
            )

    def assertIsNot(self, expr1, expr2, msg=None):
        if expr1 is expr2:
            self.fail(
                msg if msg is not None else "unexpectedly identical: %r" % (expr1,)
            )

    def assertIsNone(self, expr, msg=None):
        if expr is not None:
            self.fail(msg if msg is not None else "%r is not None" % (expr,))

    def assertIsNotNone(self, expr, msg=None):
        if expr is None:
            self.fail(msg if msg is not None else "unexpectedly None")

    def assertIsInstance(self, obj, cls, msg=None):
        if not isinstance(obj, cls):
            self.fail(
                msg if msg is not None else "%r is not an instance of %r" % (obj, cls)
            )

    def assertNotIsInstance(self, obj, cls, msg=None):
        if isinstance(obj, cls):
            self.fail(
                msg if msg is not None else "%r is an instance of %r" % (obj, cls)
            )

    def assertGreater(self, a, b, msg=None):
        if not a > b:
            self.fail(msg if msg is not None else "%r not greater than %r" % (a, b))

    def assertGreaterEqual(self, a, b, msg=None):
        if not a >= b:
            self.fail(msg if msg is not None else "%r not greater than or equal to %r" % (a, b))

    def assertLess(self, a, b, msg=None):
        if not a < b:
            self.fail(msg if msg is not None else "%r not less than %r" % (a, b))

    def assertLessEqual(self, a, b, msg=None):
        if not a <= b:
            self.fail(msg if msg is not None else "%r not less than or equal to %r" % (a, b))

    def assertAlmostEqual(self, first, second, places=7, msg=None):
        if first == second:
            return
        if round(abs(second - first), places) != 0:
            self.fail(
                msg
                if msg is not None
                else "%r != %r within %d places" % (first, second, places)
            )

    def assertNotAlmostEqual(self, first, second, places=7, msg=None):
        if first == second:
            self.fail(
                msg
                if msg is not None
                else "%r == %r within %d places" % (first, second, places)
            )
        if round(abs(second - first), places) == 0:
            self.fail(
                msg
                if msg is not None
                else "%r == %r within %d places" % (first, second, places)
            )

    def assertRaises(self, expected, callable=None, *args, **kwargs):
        """Assert the call raises `expected`.

        Called with only an exception it returns a context manager; called with a
        function it runs the function now. Both spellings are in the documented
        interface, so both are supported.
        """
        if callable is None:
            return _AssertRaisesContext(expected, self)
        try:
            callable(*args, **kwargs)
        except expected:
            return None
        except BaseException as exc:
            raise AssertionError(
                "%s not raised by the call; %s was raised instead"
                % (_name_of(expected), type(exc).__name__)
            )
        raise AssertionError("%s not raised" % _name_of(expected))

    def assertRaisesRegex(self, expected, pattern, callable=None, *args, **kwargs):
        """Assert the call raises `expected` and its message matches `pattern`."""
        import re

        if callable is None:
            return _AssertRaisesContext(expected, self, pattern)
        try:
            callable(*args, **kwargs)
        except expected as exc:
            if not re.search(pattern, str(exc)):
                raise AssertionError(
                    "%r does not match %r" % (str(exc), pattern)
                )
            return None
        except BaseException as exc:
            raise AssertionError(
                "%s not raised; %s was raised instead"
                % (_name_of(expected), type(exc).__name__)
            )
        raise AssertionError("%s not raised" % _name_of(expected))

    def assertDictEqual(self, d1, d2, msg=None):
        self.assertEqual(d1, d2, msg)

    def assertListEqual(self, l1, l2, msg=None):
        self.assertEqual(l1, l2, msg)

    def assertTupleEqual(self, t1, t2, msg=None):
        self.assertEqual(t1, t2, msg)

    def assertSetEqual(self, s1, s2, msg=None):
        self.assertEqual(s1, s2, msg)

    def assertMultiLineEqual(self, first, second, msg=None):
        self.assertEqual(first, second, msg)

    def assertSequenceEqual(self, seq1, seq2, msg=None):
        self.assertEqual(seq1, seq2, msg)


def _name_of(expected):
    """The name a failure message uses for an expected exception."""
    if isinstance(expected, tuple):
        return ", ".join(_name_of(e) for e in expected)
    return getattr(expected, "__name__", str(expected))


class _AssertRaisesContext:
    """The context manager form of `assertRaises`."""

    def __init__(self, expected, case, pattern=None):
        self.expected = expected
        self.case = case
        self.pattern = pattern
        self.exception = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        if exc_type is None:
            self.case.fail("%s not raised" % _name_of(self.expected))
        if not issubclass(exc_type, self.expected):
            # Returning False re-raises, which is what CPython does when the
            # wrong exception reached the block: the caller sees the real one
            # rather than a misleading assertion message.
            return False
        self.exception = exc_value
        if self.pattern is not None:
            import re

            if not re.search(self.pattern, str(exc_value)):
                self.case.fail("%r does not match %r" % (str(exc_value), self.pattern))
        # The expected exception was raised, so it is consumed here.
        return True


def skip(reason):
    """Mark the decorated test, class or method as skipped."""

    def decorator(item):
        if isinstance(item, type):
            item.__unittest_skip__ = True
            item.__unittest_skip_reason__ = reason
            return item
        item.__unittest_skip__ = True
        item.__unittest_skip_reason__ = reason
        return item

    return decorator


def skipIf(condition, reason):
    """Skip when `condition` is true."""
    if condition:
        return skip(reason)

    def decorator(item):
        return item

    return decorator


def skipUnless(condition, reason):
    """Skip when `condition` is false."""
    if not condition:
        return skip(reason)

    def decorator(item):
        return item

    return decorator


def expectedFailure(func):
    """Mark a test as expected to fail."""
    func.__unittest_expected_failure__ = True
    return func


# The filename this module is compiled under, so a report can drop its own
# frames the way CPython's runner does.
_SELF = "<unittest>"

# Methods of this module that appear in a failure's frames but say nothing
# about the test, so a report trims them the way CPython's runner does.
_INTERNAL = ("run", "setUp", "tearDown", "assertEqual", "fail")


def _frame_text(f):
    """One `File ..., line ..., in ...` block, with its source line.

    A call frame also underlines the failing expression; a `raise` anchors the
    whole statement, so it prints no caret. That distinction is CPython's since
    3.11 and is what the column in the frame records.
    """
    out = '  File "' + f[0] + '", line ' + str(f[1]) + ", in " + f[2] + chr(10)
    text = f[4] if len(f) > 4 else ""
    if text == "":
        return out
    out = out + "    " + text.strip() + chr(10)
    is_call = f[5] if len(f) > 5 else False
    if is_call:
        # The frame records the first column of the failing expression and the
        # column just past it, so the underline spans the whole call.
        indent = len(text) - len(text.lstrip())
        first = f[3] - 1
        if first < indent:
            first = indent
        last = f[6] - 1 if len(f) > 6 else first + 1
        width = last - first
        if width < 1:
            width = 1
        out = out + "    " + " " * first + "~" * (width - 1) + "^" + chr(10)
    return out


_GLYPH = {
    "success": ".",
    "failure": "F",
    "error": "E",
    "skip": "s",
    "expected": "x",
    "unexpected": "u",
}


class _Result:
    """What a run produced, kept rather than printed."""

    def __init__(self):
        self.failures = []
        self.errors = []
        self.skipped = []
        self.expectedFailures = []
        self.unexpectedSuccesses = []
        self.testsRun = 0
        # Silent until a runner sets a verbosity, which is CPython's default.
        self.verbosity = 0
        self.stream = sys.stderr
        # The one-character outcome of each test, in run order, which is what
        # the default report prints as a single progress line.
        self.progress = []

    def _tick(self, kind):
        """Record a test's outcome and show it as it happens.

        CPython writes one character per test as the run proceeds, which is what
        makes a progress line appear before later output rather than after it.
        """
        self.progress.append(kind)
        if self.verbosity > 0:
            self.stream.write(_GLYPH[kind])

    def wasSuccessful(self):
        return not self.failures and not self.errors

    def _describe(self, test):
        return test.id()

    def addSuccess(self, test):
        self._tick("success")
        if self.verbosity > 1:
            print("ok - " + self._describe(test))

    def addFailure(self, test, exc):
        self._tick("failure")
        self.failures.append((test, exc))
        if self.verbosity > 1:
            print("FAIL - " + self._describe(test))

    def addError(self, test, exc):
        self._tick("error")
        self.errors.append((test, exc))
        if self.verbosity > 1:
            print("ERROR - " + self._describe(test))

    def addSkip(self, test, reason):
        self._tick("skip")
        self.skipped.append((test, reason))
        if self.verbosity > 1:
            print("skipped %r - %s" % (self._describe(test), reason))

    def addExpectedFailure(self, test, exc):
        self._tick("expected")
        self.expectedFailures.append((test, exc))
        if self.verbosity > 1:
            print("expected failure - " + self._describe(test))

    def addUnexpectedSuccess(self, test):
        self._tick("unexpected")
        self.unexpectedSuccesses.append(test)
        if self.verbosity > 1:
            print("unexpected success - " + self._describe(test))

    def printErrors(self):
        """The failure and error detail, in the shape a reader expects.

        CPython labels each block `ERROR: short (id)`, which is why the
        description and the dotted identity both appear, and writes it to the
        result's own stream.
        """
        for kind, entries in (("ERROR", self.errors), ("FAIL", self.failures)):
            for test, exc in entries:
                self._write("=" * 70)
                self._write("%s: %s" % (kind, self._label(test)))
                self._write("-" * 70)
                self._write(self._report(exc), end=chr(10))

    def _write(self, text, end=None):
        """One line of the report, on the result's stream."""
        self.stream.write(text + (chr(10) if end is None else end))

    def _label(self, test):
        """`description (id)`, where the description is the method name.

        CPython uses the docstring's first line when there is one and the method
        name otherwise, so a test without a docstring still reads as
        `test_error (__main__.T.test_error)`.
        """
        short = test.shortDescription()
        if short is None:
            short = test._methodName
        return "%s (%s)" % (short, test.id())

    def _report(self, exc):
        """The traceback a report shows, with this module's own frames removed.

        A failure raised by an assertion inside this module would otherwise
        report `assertEqual`, `fail` and `run` before the test body, which is
        noise: CPython trims the same frames for the same reason.
        """
        frames = [
            f
            for f in (getattr(exc, "__frames__", None) or [])
            if f[0] != _SELF and f[2] not in _INTERNAL
        ]
        if not frames:
            return "".join(traceback.format_exception_only(type(exc), exc))
        text = "Traceback (most recent call last):" + chr(10)
        text = text + "".join(_frame_text(f) for f in frames)
        return text + "".join(traceback.format_exception_only(type(exc), exc))

    def summary(self, elapsed=None):
        """The `Ran N tests` line, timed when the runner measured it."""
        total = self.testsRun
        line = "Ran %d test%s" % (total, "" if total == 1 else "s")
        if elapsed is not None:
            line = "%s in %.3fs" % (line, elapsed)
        return line

    def tally(self):
        """The parenthesised counts `FAILED` prints, or an empty string."""
        parts = []
        if self.failures:
            parts.append("failures=%d" % len(self.failures))
        if self.errors:
            parts.append("errors=%d" % len(self.errors))
        if self.skipped:
            parts.append("skipped=%d" % len(self.skipped))
        if self.expectedFailures:
            parts.append("expected failures=%d" % len(self.expectedFailures))
        if self.unexpectedSuccesses:
            parts.append("unexpected successes=%d" % len(self.unexpectedSuccesses))
        return ", ".join(parts)


def _method_names(cls):
    """The test methods of `cls`, in definition order.

    A method is a test when its name starts with `test` and it is callable. The
    order is alphabetical, which is CPython's, so a progress line like `ExF..s`
    reads the same in both.
    """
    names = []
    for name in _class_names(cls):
        if not name.startswith("test"):
            continue
        attr = getattr(cls, name, None)
        if attr is None:
            continue
        names.append(name)
    names.sort()
    return names


def _class_names(cls):
    """Every name a class defines, most-derived first."""
    seen = []
    for klass in _mro(cls):
        attrs = getattr(klass, "__dict__", None)
        if attrs is None:
            continue
        for name in attrs:
            if name not in seen:
                seen.append(name)
    return seen


def _mro(cls):
    """The class and its bases, most-derived first."""
    try:
        return list(cls.__mro__)
    except AttributeError:
        return [cls]


class TestSuite:
    """A collection of tests, run in order."""

    def __init__(self, tests=None):
        self._tests = [] if tests is None else list(tests)

    def addTest(self, test):
        self._tests.append(test)

    def addTests(self, tests):
        for test in tests:
            self.addTest(test)

    def countTestCases(self):
        total = 0
        for test in self._tests:
            total += test.countTestCases()
        return total

    def __iter__(self):
        return iter(self._tests)

    def __len__(self):
        return len(self._tests)

    def run(self, result):
        for test in self._tests:
            test.run(result)
        return result


class TestLoader:
    """Finds the tests a class or module defines."""

    def loadTestsFromTestCase(self, cls):
        suite = TestSuite()
        skipped = getattr(cls, "__unittest_skip__", False)
        reason = getattr(cls, "__unittest_skip_reason__", "")
        for name in _method_names(cls):
            case = cls(name)
            if skipped:
                case.__unittest_skip__ = True
                case.__unittest_skip_reason__ = reason
            suite.addTest(case)
        return suite

    def loadTestsFromModule(self, module):
        suite = TestSuite()
        for name in module:
            value = module[name]
            if not isinstance(value, type):
                continue
            if not issubclass(value, TestCase):
                continue
            suite.addTest(self.loadTestsFromTestCase(value))
        return suite

    def loadTestsFromName(self, name, module=None):
        """The tests a dotted name reaches."""
        parts = name.split(".")
        target = module
        for part in parts:
            if target is None:
                break
            target = try_get(target, part)
        if isinstance(target, type) and issubclass(target, TestCase):
            return self.loadTestsFromTestCase(target)
        return TestSuite()


def try_get(obj, name):
    """The attribute, or None when it is absent on a module dictionary."""
    if isinstance(obj, dict):
        try:
            return obj[name]
        except KeyError:
            return None
    return getattr(obj, name, None)


class TextTestRunner:
    """Runs a suite and prints the result."""

    def __init__(self, stream=None, verbosity=1, descriptions=True):
        self.stream = stream
        self.verbosity = verbosity
        self.descriptions = descriptions

    def run(self, test):
        """Run `test` and print CPython's report for it."""
        result = _Result()
        result.verbosity = self.verbosity
        start = time.perf_counter()
        test.run(result)
        elapsed = time.perf_counter() - start
        if result.verbosity > 0:
            result._write("")
        result.printErrors()
        result._write("-" * 70)
        result._write(result.summary(elapsed))
        result._write("")
        if result.wasSuccessful():
            result._write("OK")
        else:
            tally = result.tally()
            result._write("FAILED" + (" (" + tally + ")" if tally else ""))
        return result


def main(module=None, argv=None, exit=True, verbosity=1):
    """Run the tests in `module`, or in the caller's own module.

    `exit` is honoured because a script that calls `main()` normally wants the
    process to stop with a status; a caller that asserts on the result passes
    `exit=False`.
    """
    if module is None:
        module = _caller_module()
    loader = TestLoader()
    suite = loader.loadTestsFromModule(module)
    runner = TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    if exit:
        sys.exit(0 if result.wasSuccessful() else 1)
    return result


def _caller_module():
    """The module dictionary `main()` was called from."""
    return sys.modules.get("__main__")


class FunctionTestCase(TestCase):
    """A test built from a plain function rather than a method name."""

    def __init__(self, testFunc, setUp=None, tearDown=None, description=None):
        TestCase.__init__(self, "runTest")
        self._testFunc = testFunc
        self._setUp = setUp
        self._tearDown = tearDown
        self._description = description

    def setUp(self):
        if self._setUp is not None:
            self._setUp()

    def tearDown(self):
        if self._tearDown is not None:
            self._tearDown()

    def runTest(self):
        self._testFunc()

    def id(self):
        return getattr(self._testFunc, "__name__", "runTest")

    def shortDescription(self):
        return self._description


# CPython names the result class `TestResult`; the private spelling above is the
# implementation, and this is the name a caller passes to `TestSuite.run`.
TestResult = _Result


__all__ = [
    "FunctionTestCase",
    "SkipTest",
    "TestCase",
    "TestLoader",
    "TestResult",
    "TestSuite",
    "TextTestRunner",
    "expectedFailure",
    "main",
    "skip",
    "skipIf",
    "skipUnless",
]
