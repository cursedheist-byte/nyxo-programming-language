//! Cross-tier equivalence: every execution tier must agree.
//!
//! Tier 0 is the original tree-walking interpreter and is the reference.  The
//! bytecode VM (Tier 1), the specializing VM (Tier 2) and the native JIT
//! (Tier 3) are optimisations over that same semantics, so for each program
//! below all four tiers must produce byte-identical standard output and the
//! same runtime error class and message.
//!
//! The programs are deliberately small so the test stays quick even when the
//! tree-walker runs them, and they are chosen to exercise the paths each tier
//! adds: slot-mode frames, integer feedback and deoptimisation, BigInt
//! promotion on overflow, floor division/modulo signs, direct self-recursion
//! in the JIT, guards that must bail out on non-integers, and the constructs
//! that stay on the interpreter (generators, `try`, closures).

use nyx_frontend::source::SourceFile;

/// The inputs live in one table so a failure names the program that diverged.
const PROGRAMS: &[(&str, &str)] = &[
    (
        "integer_arithmetic_and_overflow",
        r#"
def accumulate(n):
    total = 0
    for i in range(n):
        total = total + (i * i * 3 - i * 7 + 11) // 5
    return total

print(accumulate(400))
big = 1
for i in range(1, 30):
    big = big * i
print(big)
print(big // 7, big % 7)
print((2 ** 70) // 3, (2 ** 70) % 3)
"#,
    ),
    (
        "floor_division_and_modulo_signs",
        r#"
pairs = [(7, 3), (-7, 3), (7, -3), (-7, -3), (8, 4), (-8, 4)]
for a, b in pairs:
    print(a // b, a % b, 4 * (a // b) + a % b == a)
for x in [9, 10, 11, 12]:
    print(x // 4, x % 4)
"#,
    ),
    (
        "recursive_fibonacci_jit",
        r#"
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

print(fib(22))
"#,
    ),
    (
        "jit_guard_bails_out_on_non_integers",
        r#"
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

for i in range(14):
    print(fib(i), end=" ")
print()
print(fib(10.0))
print(fib(True))
"#,
    ),
    (
        "jit_bails_out_on_large_multiplication",
        r#"
def step(n):
    x = n * n * n
    return x

total = 0
for i in range(80):
    total = total + step(i)
print(total)
print(step(3000000))
print(step(-3000000))
"#,
    ),
    (
        "jit_bails_out_on_division_by_zero",
        r#"
def divmod_pair(a, b):
    return a // b, a % b

for i in range(1, 12):
    print(divmod_pair(100, i))
print(divmod_pair(100, 0))
"#,
    ),
    (
        "function_calls_defaults_and_keywords",
        r#"
def add3(a, b=10, c=100):
    return a + b + c

def scale(x, factor=1):
    result = x
    for i in range(factor):
        result = result * 2
    return result

for i in range(90):
    add3(i)
print(add3(1), add3(1, 2), add3(1, 2, 3))
print(add3(1, c=5), add3(a=2, b=3))
print(scale(3), scale(3, 4))
print(scale(5, factor=3))
"#,
    ),
    (
        "plain_class_methods_and_attributes",
        r#"
class Counter:
    def __init__(self, start):
        self.value = start
        self.history = []

    def bump(self, by):
        self.value = self.value + by
        return self.value

    def record(self):
        self.history.append(self.value)
        return len(self.history)

c = Counter(0)
total = 0
for i in range(90):
    total = total + c.bump(i)
print(total, c.value, c.record(), c.record())
c2 = Counter(5)
c2.extra = "own"
print(c2.value, c2.extra, hasattr(c2, "missing"), hasattr(c, "history"))
"#,
    ),
    (
        "inheritance_and_super",
        r#"
class Animal:
    kind = "animal"

    def __init__(self, name):
        self.name = name

    def speak(self):
        return self.name + " makes a sound"

class Dog(Animal):
    kind = "dog"

    def speak(self):
        return self.name + " barks"

d = Dog("rex")
print(d.speak(), d.kind, Animal.kind, isinstance(d, Animal), isinstance(d, Dog))
print(Animal("cat").speak())
"#,
    ),
    (
        "closures_cells_and_nonlocal",
        r#"
def make_counter(start):
    count = start

    def step(by):
        nonlocal count
        count = count + by
        return count

    return step

c = make_counter(10)
print(c(1), c(2), c(3))
adders = []
for i in range(4):
    adders.append(lambda x, i=i: x + i)
print([f(10) for f in adders])
"#,
    ),
    (
        "exceptions_and_finally",
        r#"
def risky(n):
    try:
        if n % 3 == 0:
            raise ValueError("multiple of three: " + str(n))
        return 100 // n
    except ZeroDivisionError as e:
        return "zero:" + str(e)
    except ValueError as e:
        return "value:" + str(e)
    finally:
        pass

for n in [0, 1, 3, 4, 6, 7]:
    print(risky(n))

try:
    [1, 2, 3][10]
except IndexError as e:
    print("index error caught")
try:
    {}["missing"]
except KeyError as e:
    print("key error caught")
"#,
    ),
    (
        "traceback_error_message",
        r#"
def inner(x):
    return x // 0

def outer(x):
    return inner(x + 1)

print(outer(41))
"#,
    ),
    (
        "dict_set_and_sorting",
        r#"
counts = {}
for i in range(150):
    key = "k" + str(i % 20)
    counts[key] = counts.get(key, 0) + i % 7
for k in sorted(counts):
    print(k, counts[k], end="; ")
print()
for i in range(0, 150, 2):
    counts.pop("k" + str(i % 20), None)
print(len(counts))
seen = set()
for word in ["pear", "apple", "fig", "apple", "pear", "kiwi"]:
    seen.add(word)
print(sorted(seen), len(seen))
values = [((i * 37) % 101) for i in range(120)]
values.sort()
print(values[:6], values[-6:])
values.sort(reverse=True)
print(values[:3])
"#,
    ),
    (
        "string_operations",
        r#"
parts = []
for i in range(60):
    parts.append("item-" + str(i))
joined = ",".join(parts)
print(len(joined), joined[:20], joined[-12:])
print(joined.count("item-1"), joined.find("item-42"))
print("  Mixed Case  ".strip().lower().replace(" ", "_"))
print("abc" * 3, "abcdef"[1:5], "abcdef"[::-1])
words = "the quick brown fox jumps over the lazy dog".split()
print(sorted(set(words)), max(len(w) for w in words))
print("{} words: {} {}".format(len(words), words[0], 12345))
"#,
    ),
    (
        "loops_break_continue_else",
        r#"
out = []
for i in range(10):
    if i % 2 == 0:
        continue
    if i > 7:
        break
    out.append(i)
else:
    out.append(-1)
print(out)

found = False
for i in range(5):
    for j in range(5):
        if i * j == 6:
            found = True
            break
    if found:
        break
print(i, j, found)

n = 0
total = 0
while n < 12:
    n += 1
    if n == 5:
        continue
    total += n
else:
    total += 1000
print(total)
"#,
    ),
    (
        "promoted_top_level_loops",
        r#"
total = 0
for i in range(10):
    if i == 8:
        break
    if i % 2 == 0:
        continue
    total = total + i
else:
    total = -1
print(total, i)

n = 0
acc = 0.0
while n < 12:
    n = n + 1
    if n == 5:
        continue
    acc = acc + n * 0.5
else:
    acc = acc + 100.0
print(n, acc)

count = 0
last = 0
for a in range(5):
    b = 0
    while b < a:
        b = b + 1
        if b == 3:
            break
        count = count + 1
    else:
        last = last + 10
print(count, last, a, b)
# New variables assigned only inside the loop are published afterwards,
# and a variable left unbound by a zero-trip loop stays unbound.
for k in range(0):
    never = 1
try:
    print(never)
except NameError as exc:
    print("still unbound:", exc)
"#,
    ),
    (
        "promoted_loop_guard_fallback",
        r#"
class Box:
    def __init__(self, v):
        self.v = v

    def __add__(self, other):
        return Box(self.v + other.v + total)

total = 0
a = Box(1)
b = Box(2)
for i in range(5):
    a = a + b
    total = total + 1
print(a.v, total)

# A shadowed `range` returns a list, so the guard must fall back; it must
# also be called exactly once per loop entry.
calls = 0
real_range = range

def range(n):
    global calls
    calls = calls + 1
    return [10, 20, 30][:n]

acc = 0
for i in range(3):
    acc = acc + i
print(acc, calls)

# A list read/written by the loop disqualifies the slot frame mid-preload.
xs = [1, 2]
same = 0
for i in range(4):
    same = same + (1 if xs == xs else 0)
print(same, i)
"#,
    ),
    (
        "promoted_loop_error",
        r#"
total = 0
for i in range(10):
    total = total + 10 // (i - 3)
print(total)
"#,
    ),
    (
        "generators_remain_on_the_interpreter",
        r#"
def squares(n):
    for i in range(n):
        yield i * i

def take(gen, k):
    out = []
    for value in gen:
        if len(out) == k:
            break
        out.append(value)
    return out

print(take(squares(10), 5))
print(sum(squares(12)))
"#,
    ),
    (
        "booleans_comparisons_and_chained",
        r#"
def classify(x):
    if 0 < x < 10:
        return "small"
    if 10 <= x < 100:
        return "medium"
    return "large"

for x in [-1, 0, 5, 10, 99, 100]:
    print(x, classify(x), end=" | ")
print()
print(True and 0 or "fallback", False or "" or [] or "last")
print(1 < 2 < 3, 1 < 2 > 3, not 0, not [1])
print(3 == 3.0, 3 is None, None is None)
"#,
    ),
    (
        "global_declaration_and_module_state",
        r#"
total = 0

def add_to_total(x):
    global total
    total = total + x
    return total

for i in range(1, 20):
    add_to_total(i)
print(total, add_to_total(100))
"#,
    ),
    (
        "mixed_numeric_operations",
        r#"
print(7 / 2, 7.0 // 2, -7.0 // 2, 7 % 2.5)
print(1.5 + 2, 3 * 0.5, 2 ** 10, 2 ** -2, 2.0 ** 0.5 > 1.41)
print(int(3.9), int(-3.9), float(7), round(2.5), round(3.5))
total = 0.0
for i in range(50):
    total += (i + 1) * 0.25
print(total)
"#,
    ),
];

/// Result of running one program at one tier, reduced to plain owned data so
/// it can be compared across iterations.
#[derive(PartialEq, Eq, Debug)]
struct Outcome {
    succeeded: bool,
    stdout: String,
    error: String,
}

fn run_at_tier(text: &str, tier: u8) -> Outcome {
    let file = SourceFile::new(
        "tier_program.nyx".to_string(),
        text.to_string(),
        nyx_frontend::Dialect::Nyxo,
    );
    nyx_runtime::set_tier(tier);
    let exec = nyx_runtime::execute(&file);
    assert!(
        exec.diagnostics.is_empty(),
        "program failed to parse: {:?}",
        exec.diagnostics
    );
    Outcome {
        succeeded: exec.succeeded(),
        stdout: exec.output(),
        error: match &exec.error {
            Some(err) => format!("{}: {}", err.class, err.message),
            None => String::new(),
        },
    }
}

#[test]
fn all_tiers_agree_on_output_and_errors() {
    // One test function owns the process-wide tier switch.  Cargo runs test
    // binaries in separate processes, so the other suites never observe it.
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(|| {
            let mut saw_error = false;
            for (name, source) in PROGRAMS {
                let reference = run_at_tier(source, 0);
                if !reference.succeeded {
                    saw_error = true;
                    assert!(
                        !reference.error.is_empty(),
                        "{name}: a failed tier-0 run must report an error"
                    );
                } else {
                    assert!(
                        !reference.stdout.is_empty(),
                        "{name}: produced no output, so the comparison is vacuous"
                    );
                }
                for tier in 1..=3u8 {
                    let got = run_at_tier(source, tier);
                    assert_eq!(
                        got.succeeded, reference.succeeded,
                        "{name}: tier {tier} disagrees with tier 0 on success"
                    );
                    assert_eq!(
                        got.error, reference.error,
                        "{name}: tier {tier} disagrees with tier 0 on the error"
                    );
                    assert_eq!(
                        got.stdout, reference.stdout,
                        "{name}: tier {tier} disagrees with tier 0 on stdout"
                    );
                }
            }
            assert!(saw_error, "the suite must include an error case");

            // The invocation counts that decide tier-up are runtime state, not
            // semantics: calling the same function many times must yield the
            // same answer as calling it once, whether it stays in the VM or is
            // promoted to native code.
            let source = r#"
def poly(x):
    return ((x * 3 + 7) * x - 5) * x + 11

results = []
for i in range(300):
    results.append(poly(i))
print(sum(results), results[0], results[1], results[299], min(results), max(results))

def gcd(a, b):
    while b != 0:
        a, b = b, a % b
    return a

total = 0
for i in range(1, 250):
    total = total + gcd(i * 6, 84)
print(total)
"#;
            let reference = run_at_tier(source, 0);
            assert!(reference.succeeded, "{:?}", reference.error);
            for tier in 1..=3u8 {
                let got = run_at_tier(source, tier);
                assert_eq!(got, reference, "tier {tier} drifted from tier 0");
            }
            // Leave the default ceiling in place for anything that follows.
            nyx_runtime::set_tier(3);
        })
        .expect("test thread starts")
        .join()
        .expect("test thread finishes");
}
