#!/usr/bin/env python3
"""Differential test for NYXO's `calendar` against CPython 3.14.7.

Every case is a small program printed to stdout, so the two runtimes can be
compared byte for byte. Seeded generation keeps a failure reproducible: rerun
with the printed seed to get the same cases back.

    python tools/gen/caldiff.py            # fixed cases, then a seeded sweep
    CAL_RANDOM=200 CAL_SEED=7 python tools/gen/caldiff.py
"""

import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NYXO = Path(os.environ.get("NYXO_BIN", r"E:/nyxo-target/x86_64-pc-windows-gnu/debug/nyxo.exe"))
PYTHON = sys.executable


def run(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8")


def compare(source, workdir, label):
    """Run `source` under both runtimes; return a diff description or None."""
    path = Path(workdir) / "case.nyx"
    path.write_text(source, encoding="utf-8", newline="\n")
    got = run([str(NYXO), "run", str(path)], workdir)
    want = run([PYTHON, str(path)], workdir)
    if got.returncode != want.returncode or got.stdout != want.stdout:
        return (
            f"--- {label} ---\n"
            f"source:\n{source}\n"
            f"--- cpython (rc={want.returncode}) ---\n{want.stdout}{want.stderr}\n"
            f"--- nyxo (rc={got.returncode}) ---\n{got.stdout}{got.stderr}"
        )
    return None


FIXED = []


def case(source):
    FIXED.append(source.strip("\n"))


# ---- leap years, ordinals, month lengths --------------------------------
case(
    """
import calendar
for y in [1, 4, 100, 400, 1900, 1996, 2000, 2023, 2024, 2100, 2400, -4, -100, 0]:
    print(y, calendar.isleap(y))
"""
)
case(
    """
import calendar
for a, b in [(2000, 2025), (0, 1), (1, 1), (1990, 2000), (-50, 50), (2020, 2020), (2000, 2001)]:
    print(a, b, calendar.leapdays(a, b))
"""
)
case(
    """
import calendar
for y, m, d in [(2024, 2, 29), (1970, 1, 1), (1, 1, 1), (9999, 12, 31), (2000, 2, 29)]:
    print(y, m, d, calendar.weekday(y, m, d))
for y, m, d in [(1, 1, 1), (0, 1, 1), (-1, 1, 1), (10000, 1, 1), (12345678, 1, 1)]:
    print("oob", y, calendar.weekday(y, m, d))
"""
)
case(
    """
import calendar
for y in [1, 1900, 1999, 2000, 2023, 2024, 9999]:
    for m in range(1, 13):
        print(y, m, calendar.monthrange(y, m))
"""
)
case(
    """
import calendar
for m in [0, 13, -1, 100]:
    try:
        calendar.monthrange(2024, m)
    except Exception as exc:
        print(type(exc).__name__, str(exc))
    try:
        calendar.month(2024, m)
    except Exception as exc:
        print(type(exc).__name__, str(exc))
"""
)
# ---- names and constants ------------------------------------------------
case(
    """
import calendar
print(len(calendar.month_name), len(calendar.month_abbr), len(calendar.day_name), len(calendar.day_abbr))
print(calendar.month_name[1:4], calendar.month_abbr[1:4])
print(calendar.day_name[0:3], calendar.day_abbr[0:3])
print(calendar.month_name[0], calendar.day_name[6])
print(calendar.mdays)
print(calendar.MONDAY, calendar.TUESDAY, calendar.WEDNESDAY, calendar.THURSDAY,
      calendar.FRIDAY, calendar.SATURDAY, calendar.SUNDAY)
print(calendar.JANUARY, calendar.FEBRUARY, calendar.MARCH, calendar.APRIL, calendar.MAY,
      calendar.JUNE, calendar.JULY, calendar.AUGUST, calendar.SEPTEMBER,
      calendar.OCTOBER, calendar.NOVEMBER, calendar.DECEMBER)
print(int(calendar.Month.MARCH), int(calendar.Day.FRIDAY))
print(calendar.Month.MARCH.name, calendar.Month.MARCH.value)
print(calendar.Day.MONDAY == 0, calendar.Day.SUNDAY == 6)
print(calendar.EPOCH, calendar._EPOCH_ORD)
"""
)
# ---- monthcalendar and week helpers -------------------------------------
case(
    """
import calendar
for y in [1999, 2000, 2024]:
    for m in range(1, 13):
        print(y, m, calendar.monthcalendar(y, m))
"""
)
case(
    """
import calendar
for w in range(1, 13):
    print(w, repr(calendar.weekheader(w)))
print(repr(calendar.weekheader(0)))
print(repr(calendar.weekheader(20)))
"""
)
# ---- TextCalendar formatting --------------------------------------------
case(
    """
import calendar
for y in [1, 999, 2024, 9999]:
    for m in [1, 2, 9, 12]:
        print(calendar.month(y, m))
"""
)
case(
    """
import calendar
for w in [0, 1, 2, 3, 5, 10]:
    for l in [0, 1, 2]:
        print(repr(calendar.month(2024, 2, w, l)))
"""
)
case(
    """
import calendar
for y in [1970, 2024]:
    for c in [2, 6, 10]:
        for m in [1, 3, 4, 12]:
            print(repr(calendar.calendar(y, 2, 1, c, m)))
"""
)
case(
    """
import calendar
for first in range(7):
    c = calendar.TextCalendar(firstweekday=first)
    print(first, repr(c.formatmonth(2024, 3)))
    print(first, repr(c.formatyear(2024, w=3, l=2, c=2, m=2)))
"""
)
case(
    """
import calendar
c = calendar.TextCalendar()
print(repr(c.formatweek([(0, 0), (1, 1), (0, 2), (31, 3), (0, 4), (0, 5), (0, 6)], 5)))
print(repr(c.formatweek([(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)], 1)))
print(repr(c.formatmonthname(2024, 1, 20)))
print(repr(c.formatmonthname(2024, 1, 40, withyear=False)))
for d in range(7):
    print(repr(c.formatweekday(d, 3)), repr(c.formatweekday(d, 9)), repr(c.formatweekday(d, 2)))
"""
)
case(
    """
import calendar
for first in range(7):
    c = calendar.Calendar(firstweekday=first)
    print(first, list(c.iterweekdays()))
    print(c.getfirstweekday())
print(calendar.Calendar(-1).firstweekday, calendar.Calendar(13).firstweekday)
big = calendar.Calendar(0)
big.firstweekday = 20
print(big.firstweekday)
"""
)
# ---- itermonth* families ------------------------------------------------
case(
    """
import calendar
for first in range(7):
    c = calendar.Calendar(firstweekday=first)
    for y, m in [(2024, 1), (2024, 2), (1999, 12), (2000, 2)]:
        print(first, y, m, list(c.itermonthdays(y, m)))
        print(first, y, m, list(c.itermonthdays2(y, m)))
        print(first, y, m, list(c.itermonthdays3(y, m)))
        print(first, y, m, list(c.itermonthdays4(y, m)))
"""
)
case(
    """
import calendar
c = calendar.Calendar(3)
print(c.monthdatescalendar(2024, 2))
print(c.monthdays2calendar(2024, 2))
print(c.monthdayscalendar(2024, 2))
print(len(c.monthdatescalendar(2024, 2)))
"""
)
case(
    """
import calendar
c = calendar.Calendar(0)
for width in [1, 2, 3, 4, 5, 6, 12, 13]:
    d = c.yeardatescalendar(2024, width)
    n = c.yeardays2calendar(2024, width)
    k = c.yeardayscalendar(2024, width)
    print(width, len(d), [len(r) for r in d])
    print(width, len(n), [len(r) for r in n])
    print(width, len(k), [len(r) for r in k])
    print(width, d[0][0][0][0], n[0][0][0], k[0][0][0])
"""
)
# ---- HTMLCalendar -------------------------------------------------------
case(
    """
import calendar
c = calendar.HTMLCalendar()
print(c.formatday(0, 0))
print(c.formatday(1, 0), c.formatday(31, 6))
print(c.formatweek([(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6)]))
print(c.formatweekheader())
for d in range(7):
    print(c.formatweekday(d))
print(c.formatmonthname(2024, 1))
print(c.formatmonthname(2024, 1, withyear=False))
print(repr(c.formatmonth(2024, 2)))
print(repr(c.formatmonth(2024, 2, withyear=False)))
for width in [1, 2, 3, 4, 6, 12]:
    print(width, repr(c.formatyear(2024, width)))
"""
)
case(
    """
import calendar
c = calendar.HTMLCalendar()
print(repr(c.formatyearpage(2024)))
print(repr(c.formatyearpage(2024, width=4, css=None)))
print(repr(c.formatyearpage(2024, css="x.css", encoding="ascii")))
print(repr(c.formatyearpage(2024, encoding="latin-1")))
"""
)
case(
    """
import calendar
for first in range(7):
    c = calendar.HTMLCalendar(firstweekday=first)
    print(first, repr(c.formatmonth(2024, 3)))
    print(first, repr(c.formatyear(2024, 4)))
"""
)
# ---- LocaleCalendar ----------------------------------------------------
case(
    """
import calendar
print(repr(calendar.LocaleTextCalendar().formatmonth(2024, 2)))
print(repr(calendar.LocaleHTMLCalendar().formatmonth(2024, 2)))
print(repr(calendar.LocaleTextCalendar(locale="C").formatmonth(2024, 2)))
print(repr(calendar.LocaleTextCalendar(firstweekday=6, locale="C").formatyear(2024, 2, 1, 3, 2)))
print(repr(calendar.LocaleHTMLCalendar(locale="C").formatyearpage(2024)))
"""
)
# ---- module-level state -------------------------------------------------
case(
    """
import calendar
print(calendar.firstweekday())
for first in range(7):
    calendar.setfirstweekday(first)
    print(first, calendar.firstweekday(), calendar.monthcalendar(2024, 2)[0])
calendar.setfirstweekday(0)
for bad in [-1, 7, 100]:
    try:
        calendar.setfirstweekday(bad)
    except Exception as exc:
        print(type(exc).__name__, str(exc))
"""
)
case(
    """
import calendar
print(repr(calendar.formatstring(["a", "bb", "ccc"])))
print(repr(calendar.formatstring(["a", "bb", "ccc"], 5)))
print(repr(calendar.formatstring(["a", "bb", "ccc"], 6, 2)))
print(repr(calendar.formatstring([])))
print(repr(calendar.formatstring(["x"])))
"""
)
# ---- timegm -------------------------------------------------------------
case(
    """
import calendar
for t in [(1970, 1, 1, 0, 0, 0, 0, 0, 0), (2024, 2, 29, 12, 34, 56, 0, 0, 0),
          (2000, 1, 1, 0, 0, 0, 0, 0, 0), (1, 1, 1, 0, 0, 0, 0, 0, 0),
          (2038, 1, 19, 3, 14, 7, 0, 0, 0), (1969, 12, 31, 23, 59, 59, 0, 0, 0)]:
    print(t, calendar.timegm(t))
print(calendar.timegm((1970, 1, 1, 0, 0, 0)))
"""
)
# ---- errors -------------------------------------------------------------
case(
    """
import calendar
print(issubclass(calendar.IllegalMonthError, ValueError),
      issubclass(calendar.IllegalMonthError, IndexError))
print(issubclass(calendar.IllegalWeekdayError, ValueError))
e = calendar.IllegalMonthError(13)
print(e.month, str(e), repr(e))
e = calendar.IllegalWeekdayError(9)
print(e.weekday, str(e), repr(e))
try:
    calendar.weekday(2024, 13, 1)
except Exception as exc:
    print(type(exc).__name__, str(exc))
try:
    calendar.weekday(2024, 1, 32)
except Exception as exc:
    print(type(exc).__name__, str(exc))
print(calendar.error is ValueError)
"""
)
# ---- IntEnum month arguments -------------------------------------------
case(
    """
import calendar
c = calendar.Calendar()
for m in calendar.Month:
    print(repr(c.monthdays2calendar(2024, m)))
    print(repr(calendar.monthrange(2024, m)))
    print(repr(calendar.month(2024, m)))
    print(repr(c.formatmonthname(2024, m, 20)))
"""
)


def random_cases(count, seed):
    """Generate `count` programs exercising the formatting surface."""
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        first = rng.randrange(7)
        year = rng.choice([1, 2, 100, 400, 1900, 1970, 1999, 2000, 2023, 2024, 2100, 9999])
        month = rng.randrange(1, 13)
        w = rng.randrange(0, 11)
        l = rng.randrange(0, 4)
        c = rng.randrange(1, 12)
        m = rng.randrange(1, 13)
        width = rng.randrange(1, 14)
        out.append(
            f"""
import calendar
c = calendar.TextCalendar({first})
print(repr(c.formatmonth({year}, {month}, {w}, {l})))
print(repr(c.formatyear({year}, {w}, {l}, {c}, {m})))
print(repr(c.formatmonthname({year}, {month}, {rng.randrange(1, 80)})))
print(calendar.monthcalendar({year}, {month}))
print(repr(calendar.weekheader({rng.randrange(0, 15)})))
print(repr(calendar.HTMLCalendar({first}).formatmonth({year}, {month})))
print(repr(calendar.HTMLCalendar({first}).formatyear({year}, {width})))
print(repr(calendar.HTMLCalendar({first}).formatyearpage({year}, {width})))
print(list(calendar.Calendar({first}).itermonthdays3({year}, {month})))
print(list(calendar.Calendar({first}).itermonthdays4({year}, {month})))
print(calendar.Calendar({first}).yeardays2calendar({year}, {width}))
"""
        )
    return out


def main():
    count = int(os.environ.get("CAL_RANDOM", "60"))
    seed = int(os.environ.get("CAL_SEED", "20240601"))
    cases = list(FIXED) + random_cases(count, seed)
    workdir = tempfile.mkdtemp(prefix="caldiff-")
    failures = 0
    try:
        for i, source in enumerate(cases):
            diff = compare(source, workdir, f"case {i}")
            if diff:
                failures += 1
                print(diff)
                print()
                if failures >= 5:
                    print("stopping after 5 failures")
                    break
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    print(f"cases: {len(cases)}  failures: {failures}  seed: {seed}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
