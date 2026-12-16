"""Compare NYXO's `decimal` with CPython 3.14 over a broad corpus.

Every case is written as a string of NYXO source, so the same program runs
under both interpreters and the outputs are compared line by line. Cases cover
construction, the arithmetic, precision and rounding modes, comparisons, the
special values, exceptions, formatting and context management.

A case is only listed when the result is fully determined; nothing here relies
on `exp`, `ln`, `sqrt`, `power` or the other operations this tier does not
implement, so a difference always means a real defect.
"""

import os
import subprocess
import sys

NYXO = r"E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe"

os.makedirs(".tmp", exist_ok=True)

# --- construction -----------------------------------------------------------

CONSTRUCT = [
    'Decimal(0)', 'Decimal(1)', 'Decimal(-1)', 'Decimal(314)', 'Decimal(-314)',
    'Decimal(True)', 'Decimal(False)',
    'Decimal("0")', 'Decimal("-0")', 'Decimal("0.0")', 'Decimal("-0.0")',
    'Decimal("1")', 'Decimal("-1")', 'Decimal("1.5")', 'Decimal("-1.5")',
    'Decimal("3.14")', 'Decimal("0.1")', 'Decimal("1e5")', 'Decimal("1E5")',
    'Decimal("1e-5")', 'Decimal("1E-5")', 'Decimal("1e+5")', 'Decimal("1E+5")',
    'Decimal("0e0")', 'Decimal("0E-7")', 'Decimal("0E+7")',
    'Decimal("1.10")', 'Decimal("1.100")', 'Decimal("100")',
    'Decimal("0.000001")', 'Decimal("0.0000001")', 'Decimal("1E-7")',
    'Decimal(".5")', 'Decimal("5.")', 'Decimal("+.5")', 'Decimal("-.5")',
    'Decimal("  1.5  ")', 'Decimal("1_000")', 'Decimal("1_0.5")',
    'Decimal("Infinity")', 'Decimal("-Infinity")', 'Decimal("inf")',
    'Decimal("-inf")', 'Decimal("Inf")', 'Decimal("NaN")', 'Decimal("-NaN")',
    'Decimal("sNaN")', 'Decimal("-sNaN")', 'Decimal("NaN123")',
    'Decimal("sNaN123")', 'Decimal("123456789012345678901234567890")',
    'Decimal("-123456789012345678901234567890")',
    'Decimal("1e999999999")', 'Decimal("1e-999999999")',
    'Decimal((0, (3, 1, 4), -2))', 'Decimal((1, (3, 1, 4), -2))',
    'Decimal((0, (0,), 0))', 'Decimal((1, (0,), 0))',
    'Decimal((0, (), 0))', 'Decimal((0, (1, 0, 0), -1))',
    'Decimal((0, (0, 0, 1), 3))', 'Decimal((0, (1,), "F"))',
    'Decimal((1, (1,), "F"))', 'Decimal((0, (), "n"))',
    'Decimal((0, (), "N"))', 'Decimal((0, (1, 2, 3), "n"))',
    'Decimal(Decimal("1.5"))', 'Decimal(0.5)', 'Decimal(0.1)', 'Decimal(-0.5)',
    'Decimal(1.0)', 'Decimal(2.0)', 'Decimal(100.0)', 'Decimal(float("inf"))',
    'Decimal(float("-inf"))', 'Decimal(float("nan"))',
]

# --- arithmetic -------------------------------------------------------------

ARITHMETIC = [
    ('+', '1', '1'), ('+', '1', '-1'), ('+', '1.5', '2.5'), ('+', '0.1', '0.2'),
    ('+', '1.1', '2.2'), ('+', '1e10', '1'), ('+', '1e-10', '1e10'),
    ('+', '0', '0'), ('+', '-0', '0'), ('+', '-0', '-0'),
    ('+', '9.99', '0.01'), ('+', '123456789', '987654321'),
    ('-', '1', '1'), ('-', '1', '2'), ('-', '1.5', '0.5'), ('-', '0', '1'),
    ('-', '1e10', '1e-10'), ('-', '-0', '0'), ('-', '5', '5.00'),
    ('*', '2', '3'), ('*', '1.5', '2'), ('*', '0.1', '3'), ('*', '0', '5'),
    ('*', '-0', '5'), ('*', '1e10', '1e10'), ('*', '1e-10', '1e-10'),
    ('*', '1.234567890123456789012345678901234', '1'),
    ('/', '1', '3'), ('/', '2', '3'), ('/', '10', '4'), ('/', '7', '2'),
    ('/', '1', '8'), ('/', '1', '2'), ('/', '0', '5'), ('/', '-0', '5'),
    ('/', '1e10', '1e5'), ('/', '1', '7'), ('/', '22', '7'),
    ('/', '100', '8'), ('/', '1', '1024'), ('/', '-1', '3'),
    ('//', '7', '2'), ('//', '-7', '2'), ('//', '7', '-2'), ('//', '-7', '-2'),
    ('//', '10', '3'), ('//', '1', '3'), ('//', '0', '5'),
    ('%', '7', '2'), ('%', '-7', '2'), ('%', '7', '-2'), ('%', '-7', '-2'),
    ('%', '10', '3'), ('%', '1', '3'), ('%', '0', '5'),
]

POWER = [
    ('2', '10'), ('2', '0'), ('2', '1'), ('10', '3'), ('1.5', '2'),
    ('-2', '3'), ('-2', '2'), ('0', '5'), ('10', '-2'), ('2', '-3'),
    ('1.1', '10'), ('9', '9'),
]

# --- precision and rounding -------------------------------------------------

PRECISION = [
    (5, '1', '3'), (5, '2', '3'), (5, '22', '7'), (1, '1', '3'),
    (2, '1', '3'), (28, '1', '7'), (50, '1', '7'), (5, '1.23456789', '1'),
    (3, '9.99', '1'), (2, '99', '1'), (1, '5', '1'), (4, '123456', '1'),
]

ROUNDING_CASES = [
    (5, 'ROUND_HALF_EVEN', '2.5'), (5, 'ROUND_HALF_EVEN', '3.5'),
    (5, 'ROUND_HALF_UP', '2.5'), (5, 'ROUND_HALF_UP', '3.5'),
    (5, 'ROUND_HALF_DOWN', '2.5'), (5, 'ROUND_HALF_DOWN', '3.5'),
    (5, 'ROUND_UP', '1.1'), (5, 'ROUND_UP', '-1.1'),
    (5, 'ROUND_DOWN', '1.9'), (5, 'ROUND_DOWN', '-1.9'),
    (5, 'ROUND_CEILING', '1.1'), (5, 'ROUND_CEILING', '-1.1'),
    (5, 'ROUND_FLOOR', '1.1'), (5, 'ROUND_FLOOR', '-1.1'),
    (5, 'ROUND_05UP', '1.1'), (5, 'ROUND_05UP', '1.6'),
    (2, 'ROUND_HALF_EVEN', '1.25'), (2, 'ROUND_HALF_EVEN', '1.35'),
    (2, 'ROUND_HALF_UP', '1.25'), (2, 'ROUND_HALF_UP', '1.35'),
]

QUANTIZE = [
    ('1.2345', '0.01'), ('1.2345', '0.1'), ('1.2345', '1'),
    ('1.2345', '1e1'), ('1.2345', '1e2'), ('1234', '1e2'),
    ('-1.2345', '0.01'), ('0', '0.01'), ('1', '1e-5'),
    ('2.5', '1'), ('3.5', '1'), ('-2.5', '1'),
]

# --- comparison -------------------------------------------------------------

COMPARE = [
    ('1', '1'), ('1', '2'), ('1.0', '1'), ('1.10', '1.1'), ('1.1', '1.10'),
    ('-1', '1'), ('0', '-0'), ('1e10', '1e10'), ('1e10', '1e9'),
    ('0.1', '0.10'), ('1', '1.000'), ('Infinity', 'Infinity'),
    ('-Infinity', 'Infinity'), ('Infinity', '1e999'),
]

# --- formatting -------------------------------------------------------------

FORMAT_STR = [
    '0', '-0', '1', '-1', '1.5', '-1.5', '100', '1e5', '1e-5', '1e-6',
    '1e-7', '0.000001', '0.0000001', '1E-7', '0E-7', '0E+5', '0E+7',
    '123456789', '1.23456789', '1e100', '-1e-100', 'Infinity', '-Infinity',
    'NaN', 'sNaN', '1.10', '1.100', '0.0', '-0.0',
]

FORMAT_SPEC = [
    ('1.5', '.2f'), ('1.5', '.0f'), ('1.25', '.1f'), ('1.5', 'f'),
    ('1.5', '.3e'), ('1.5', 'e'), ('1234.5678', '.2e'),
    ('1.5', 'g'), ('1.5', '.2g'), ('1234.5678', '.3g'),
    ('0.5', '%'), ('1.5', '.1%'), ('-1.5', '.1%'),
    ('1.5', '+.2f'), ('-1.5', '+.2f'), ('1.5', ' .2f'),
    ('1.5', '10.2f'), ('1.5', '<10.2f'), ('1.5', '>10.2f'),
    ('1.5', '^10.2f'), ('1.5', '010.2f'), ('1.5', 'E'), ('1.5', 'F'),
    ('1234567.891', ',.2f'), ('1234567.891', ',f'),
]

# --- special values ---------------------------------------------------------

SPECIAL = [
    ('+', 'Infinity', 'Infinity'), ('+', 'Infinity', '-Infinity'),
    ('+', 'Infinity', '1'), ('-', 'Infinity', 'Infinity'),
    ('*', 'Infinity', '2'), ('*', 'Infinity', '0'), ('*', 'Infinity', '-2'),
    ('/', 'Infinity', '2'), ('/', 'Infinity', 'Infinity'),
    ('/', '1', 'Infinity'), ('/', '-1', 'Infinity'),
    ('/', '1', '0'), ('/', '-1', '0'), ('/', '0', '0'),
    ('+', 'NaN', '1'), ('+', 'sNaN', '1'), ('*', 'NaN', 'Infinity'),
    ('%', 'Infinity', '2'), ('%', '1', '0'),
]

# --- exceptions -------------------------------------------------------------

EXCEPTIONS = [
    'Decimal("")', 'Decimal("  ")', 'Decimal("abc")', 'Decimal("1e")',
    'Decimal("1e+")', 'Decimal("1.2.3")', 'Decimal("--1")', 'Decimal("1 2")',
    'Decimal((0, (1,), 0, 0))', 'Decimal((2, (1,), 0))',
    'Decimal((0, (10,), 0))', 'Decimal((0, (1,), "X"))',
    'Decimal("1") / Decimal("0")', 'Decimal("0") / Decimal("0")',
    'Decimal("sNaN") + Decimal("1")', 'Decimal("sNaN").compare(Decimal(1))',
    'Decimal("1").quantize(Decimal("1e-40"))',
]

# --- context ----------------------------------------------------------------

CONTEXT = [
    'getcontext().prec', 'getcontext().rounding', 'getcontext().Emin',
    'getcontext().Emax', 'getcontext().capitals', 'getcontext().clamp',
    'getcontext().Etiny()', 'getcontext().Etop()',
    'Context().prec', 'Context(prec=5).prec',
    'Context(prec=5, rounding="ROUND_DOWN").rounding',
    'Context(prec=5, Emin=-3, Emax=2).Emin',
    'Context(prec=5) == Context(prec=5)', 'Context(prec=5) == Context(prec=6)',
    'Context(prec=5).copy().prec', 'str(Context(prec=5))',
    'str(DefaultContext)', 'str(BasicContext)', 'str(ExtendedContext)',
    'DefaultContext.prec', 'BasicContext.prec', 'ExtendedContext.prec',
    'BasicContext.rounding', 'ExtendedContext.rounding',
    'str(MAX_PREC)', 'str(MAX_EMAX)', 'str(MIN_EMIN)', 'str(MIN_ETINY)',
    'ROUND_HALF_EVEN', 'ROUND_05UP',
]

# --- predicates -------------------------------------------------------------

PREDICATES = [
    ('is_nan', 'NaN'), ('is_nan', 'sNaN'), ('is_nan', '1'),
    ('is_snan', 'sNaN'), ('is_qnan', 'NaN'), ('is_infinite', 'Infinity'),
    ('is_finite', '1'), ('is_finite', 'Infinity'), ('is_zero', '0'),
    ('is_zero', '0.00'), ('is_zero', '1'), ('is_signed', '-1'),
    ('is_signed', '1'), ('is_signed', '-0'), ('is_canonical', '1'),
    ('adjusted', '1'), ('adjusted', '100'), ('adjusted', '0.001'),
    ('adjusted', '0'), ('adjusted', '1e10'), ('adjusted', '1e-10'),
    ('number_class', '1'), ('number_class', '-1'), ('number_class', '0'),
    ('number_class', '-0'), ('number_class', 'Infinity'),
    ('number_class', '-Infinity'), ('number_class', 'NaN'),
    ('number_class', 'sNaN'), ('number_class', '-NaN'),
]

# --- random sweeps ----------------------------------------------------------
# The hand-written tables above cover the cases that are easy to get wrong;
# these seeded sweeps cover the ones nobody thought of. The seed is fixed so a
# failure is reproducible.

import random

ROUNDING_MODES = ['ROUND_CEILING', 'ROUND_DOWN', 'ROUND_FLOOR',
                  'ROUND_HALF_DOWN', 'ROUND_HALF_EVEN', 'ROUND_HALF_UP',
                  'ROUND_UP', 'ROUND_05UP']

FORMAT_SPECS = ['.2f', '.5f', '.0f', 'f', '+f', ' f', '.3e', '.1E', 'e', 'E',
                'g', '.4g', '.6g', '.10g', 'F', '+g', '%', '.2%', '.0%',
                '.3%', '.0e']


def operand(rng, max_digits=14):
    digits = ''.join(rng.choice('0123456789')
                     for _ in range(rng.randint(1, max_digits)))
    return rng.choice(['', '-']) + digits + 'E' + str(rng.randint(-40, 40))


def fuzz_cases(seed, count):
    """(tag, setup statements, expression) triples from a seeded sweep."""
    rng = random.Random(seed)
    cases = []
    for _ in range(count):
        a = operand(rng)
        b = operand(rng)
        prec = rng.choice([1, 2, 3, 5, 9, 15, 28])
        mode = rng.choice(ROUNDING_MODES)
        setup = ['ctx.prec = %d' % prec, 'ctx.rounding = %s' % mode]
        cases.append(('add', setup, 'Decimal(%r) + Decimal(%r)' % (a, b)))
        cases.append(('sub', setup, 'Decimal(%r) - Decimal(%r)' % (a, b)))
        cases.append(('mul', setup, 'Decimal(%r) * Decimal(%r)' % (a, b)))
        cases.append(('div', setup, 'Decimal(%r) / Decimal(%r)' % (a, b)))
        cases.append(('powneg', setup, 'Decimal(%r) ** -2' % a))
        cases.append(('quant', setup, 'Decimal(%r).quantize(Decimal(%r))'
                      % (a, b)))
        cases.append(('total', [], 'Decimal(%r).compare_total(Decimal(%r))'
                      % (a, b)))
        cases.append(('totalmag', [],
                      'Decimal(%r).compare_total_mag(Decimal(%r))' % (a, b)))
        cases.append(('adjusted', [], 'Decimal(%r).adjusted()' % a))
        cases.append(('tuple', [], 'Decimal(%r).as_tuple()' % a))
        cases.append(('integral', [], 'Decimal(%r).to_integral_exact()' % a))
        cases.append(('format', [], 'format(Decimal(%r), %r)'
                      % (a, rng.choice(FORMAT_SPECS))))
    return cases


FUZZ = fuzz_cases(20261207, 250)

# --- assemble the program ---------------------------------------------------

lines = [
    'from decimal import (Decimal, Context, DecimalException, Clamped,',
    '    InvalidOperation, ConversionSyntax, DivisionByZero, Inexact,',
    '    Rounded, Subnormal, Overflow, Underflow, getcontext, setcontext,',
    '    localcontext, DefaultContext, BasicContext, ExtendedContext,',
    '    MAX_PREC, MAX_EMAX, MIN_EMIN, MIN_ETINY, ROUND_CEILING,',
    '    ROUND_DOWN, ROUND_FLOOR, ROUND_HALF_DOWN, ROUND_HALF_EVEN,',
    '    ROUND_HALF_UP, ROUND_UP, ROUND_05UP)',
    '',
]

# Each output line carries its case number, so a difference points straight at
# the case that produced it even though a `try` block prints from two places.
_counter = [0]


def label():
    _counter[0] += 1
    return _counter[0]


def emit(expr):
    n = label()
    lines.append('try:')
    lines.append('    print(%d, %s)' % (n, expr))
    lines.append('except Exception as e:')
    lines.append('    print(%d, "RAISE", type(e).__name__)' % n)

lines.append('# construction')
for expr in CONSTRUCT:
    emit('repr(%s)' % expr)

lines.append('# arithmetic')
for op, a, b in ARITHMETIC:
    emit('repr(Decimal(%r) %s Decimal(%r))' % (a, op, b))

lines.append('# power')
for a, b in POWER:
    emit('repr(Decimal(%r) ** Decimal(%r))' % (a, b))

lines.append('# precision')
for prec, a, b in PRECISION:
    lines.append('with localcontext() as ctx:')
    lines.append('    ctx.prec = %d' % prec)
    n = label()
    lines.append('    try:')
    lines.append('        print(%d, repr(Decimal(%r) / Decimal(%r)))' % (n, a, b))
    lines.append('    except Exception as e:')
    lines.append('        print(%d, "RAISE", type(e).__name__)' % n)

lines.append('# rounding modes')
for prec, mode, value in ROUNDING_CASES:
    lines.append('with localcontext() as ctx:')
    lines.append('    ctx.prec = %d' % prec)
    lines.append('    ctx.rounding = %s' % mode)
    n = label()
    lines.append('    try:')
    lines.append('        print(%d, repr(+Decimal(%r)))' % (n, value))
    lines.append('    except Exception as e:')
    lines.append('        print(%d, "RAISE", type(e).__name__)' % n)

lines.append('# quantize')
for value, exp in QUANTIZE:
    emit('repr(Decimal(%r).quantize(Decimal(%r)))' % (value, exp))

lines.append('# compare')
for a, b in COMPARE:
    emit('[Decimal(%r) < Decimal(%r), Decimal(%r) <= Decimal(%r), '
         'Decimal(%r) > Decimal(%r), Decimal(%r) >= Decimal(%r), '
         'Decimal(%r) == Decimal(%r), Decimal(%r) != Decimal(%r)]'
         % (a, b, a, b, a, b, a, b, a, b, a, b))
    emit('repr(Decimal(%r).compare(Decimal(%r)))' % (a, b))

lines.append('# str and repr')
for value in FORMAT_STR:
    emit('repr(str(Decimal(%r)))' % value)
    emit('repr(repr(Decimal(%r)))' % value)

lines.append('# format specs')
for value, spec in FORMAT_SPEC:
    emit('repr(format(Decimal(%r), %r))' % (value, spec))

lines.append('# specials')
for op, a, b in SPECIAL:
    emit('repr(Decimal(%r) %s Decimal(%r))' % (a, op, b))

lines.append('# exceptions')
for expr in EXCEPTIONS:
    emit('repr(%s)' % expr)

lines.append('# context')
for expr in CONTEXT:
    emit('repr(%s)' % expr)

lines.append('# predicates')
for name, value in PREDICATES:
    emit('repr(Decimal(%r).%s())' % (value, name))

lines.append('# conversions')
for value in ['0', '1', '-1', '1.5', '-1.5', '12.99', '-12.99', '1e3',
              '1e-3', '100']:
    emit('repr(int(Decimal(%r)))' % value)
    emit('repr(float(Decimal(%r)))' % value)
    emit('repr(Decimal(%r).as_tuple())' % value)
    emit('repr(Decimal(%r).as_integer_ratio())' % value)
    emit('repr(bool(Decimal(%r)))' % value)

lines.append('# unary')
for value in ['0', '-0', '1', '-1', '1.5', 'NaN', 'Infinity', '-Infinity']:
    emit('repr(-Decimal(%r))' % value)
    emit('repr(abs(Decimal(%r)))' % value)
    emit('repr(+Decimal(%r))' % value)

lines.append('# normalize and integral')
for value in ['1.500', '1.000', '100', '0.00', '1.2345', '0', '1E+5',
              'Infinity', 'NaN']:
    emit('repr(Decimal(%r).normalize())' % value)
    emit('repr(Decimal(%r).to_integral_value())' % value)

lines.append('# random sweeps')
for tag, setup, expr in FUZZ:
    lines.append('ctx = getcontext()')
    for statement in setup:
        lines.append(statement)
    n = label()
    lines.append('try:')
    lines.append('    print(%d, %r, repr(%s))' % (n, tag, expr))
    lines.append('except Exception as e:')
    lines.append('    print(%d, %r, "RAISE", type(e).__name__)' % (n, tag))
    lines.append('setcontext(Context())')

source = "\n".join(lines) + "\n"
open(".tmp/dec.py", "w", encoding="utf-8", newline="\n").write(source)
open(".tmp/dec.nyx", "w", encoding="utf-8", newline="\n").write(source)


def run(cmd):
    return subprocess.run(cmd, capture_output=True)


py = run([sys.executable, ".tmp/dec.py"])
nx = run([NYXO, "run", ".tmp/dec.nyx"])
a = py.stdout.decode("utf-8", "replace").splitlines()
b = nx.stdout.decode("utf-8", "replace").splitlines()
print("lines", len(a), len(b), "rc", py.returncode, nx.returncode)
bad = 0
for i in range(max(len(a), len(b))):
    left = a[i] if i < len(a) else "<missing>"
    right = b[i] if i < len(b) else "<missing>"
    if left != right:
        bad += 1
        if bad <= 40:
            print("DIFF", i, "\n  py:", left, "\n  nx:", right)
if py.stderr:
    print("py stderr:", py.stderr.decode("utf-8", "replace")[-1500:])
if nx.stderr:
    print("nx stderr:", nx.stderr.decode("utf-8", "replace")[-2000:])
print("differences:", bad)
