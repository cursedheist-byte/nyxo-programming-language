//! `datetime`.
//!
//! `docs/spec/02-python-compatibility.md` puts `datetime` in the Must-ship
//! tier. The module is built the same way `pathlib` is: `date`, `datetime`,
//! `time` and `timedelta` are real classes whose methods are generated NYXO
//! source forwarding to `__dt_*` built-ins.
//!
//! Storage is deliberately flat. A date keeps its three fields, a datetime keeps
//! a date and a clock time and an optional offset, and a `timedelta` keeps one
//! signed count of microseconds. The calendar arithmetic runs on the ordinal
//! day number from Howard Hinnant's `days_from_civil`, so month lengths, leap
//! years and `weekday()` need no special cases and no table.
//!
//! `strptime` reads the same directives `strftime` writes, so a value round-trips
//! through its own format. A directive it does not recognise, or a string that
//! does not consume exactly, raises `ValueError` rather than guessing: a parser
//! that silently mis-reads a format is worse than one that refuses.

use std::cell::RefCell;
use std::rc::Rc;

use crate::interp::Interp;
use crate::value::{Builtin, Class, Dict, Instance, NyxError, Value};

/// Every `__dt_*` helper the generated method bodies can name. The interpreter
/// registers these in a generated function's closure, so the list has to be
/// static.
pub static HELPER_NAMES: &[&str] = &[
    "__dt_today",
    "__dt_now",
    "__dt_fromtimestamp",
    "__dt_tz_repr",
    "__dt_tz_init",
    // `build_class` derives the helper name from the class name, so the
    // constructor arm answers to the generated spelling too.
    "__dt_timezone_init",
    "__dt_tz_utcoffset",
    "__dt_tz_tzname",
    "__dt_tz_eq",
    "__dt_tz_hash",
    "__dt_datetime_tzinfo",
    "__dt_datetime_fold",
    "__dt_datetime_utcoffset",
    "__dt_datetime_timetz",
    "__dt_datetime_astimezone",
    "__dt_time_tzinfo",
    "__dt_time_fold",
    "__dt_time_utcoffset",
    "__st_repr",
    "__st_getitem",
    "__st_len",
    "__st_eq",
    "__dt_fromordinal",
    "__dt_date_fromisoformat",
    "__dt_datetime_fromisoformat",
    "__dt_strptime",
    "__dt_date_init",
    "__dt_date_year",
    "__dt_date_month",
    "__dt_date_day",
    "__dt_date_isoformat",
    "__dt_date_weekday",
    "__dt_date_isoweekday",
    "__dt_date_toordinal",
    "__dt_date_strftime",
    "__dt_date_replace",
    "__dt_date_timetuple",
    "__dt_datetime_timetuple",
    "__dt_date_add",
    "__dt_date_sub",
    "__dt_date_eq",
    "__dt_date_lt",
    "__dt_date_le",
    "__dt_date_gt",
    "__dt_date_ge",
    "__dt_date_hash",
    "__dt_date_str",
    "__dt_date_repr",
    "__dt_datetime_init",
    "__dt_datetime_hour",
    "__dt_datetime_minute",
    "__dt_datetime_second",
    "__dt_datetime_microsecond",
    "__dt_datetime_date",
    "__dt_datetime_time",
    "__dt_datetime_timestamp",
    "__dt_datetime_isoformat",
    "__dt_datetime_strftime",
    "__dt_datetime_weekday",
    "__dt_datetime_isoweekday",
    "__dt_datetime_year",
    "__dt_datetime_month",
    "__dt_datetime_day",
    "__dt_datetime_replace",
    "__dt_datetime_add",
    "__dt_datetime_sub",
    "__dt_datetime_eq",
    "__dt_datetime_lt",
    "__dt_datetime_le",
    "__dt_datetime_gt",
    "__dt_datetime_ge",
    "__dt_datetime_hash",
    "__dt_datetime_str",
    "__dt_datetime_repr",
    "__dt_time_init",
    "__dt_time_hour",
    "__dt_time_minute",
    "__dt_time_second",
    "__dt_time_microsecond",
    "__dt_time_isoformat",
    "__dt_time_strftime",
    "__dt_time_replace",
    "__dt_time_eq",
    "__dt_time_lt",
    "__dt_time_hash",
    "__dt_time_str",
    "__dt_time_repr",
    "__dt_timedelta_init",
    "__dt_timedelta_days",
    "__dt_timedelta_seconds",
    "__dt_timedelta_microseconds",
    "__dt_timedelta_total_seconds",
    "__dt_timedelta_add",
    "__dt_timedelta_sub",
    "__dt_timedelta_neg",
    "__dt_timedelta_mul",
    "__dt_timedelta_truediv",
    "__dt_timedelta_eq",
    "__dt_timedelta_lt",
    "__dt_timedelta_le",
    "__dt_timedelta_gt",
    "__dt_timedelta_ge",
    "__dt_timedelta_hash",
    "__dt_timedelta_str",
    "__dt_timedelta_repr",
];

fn builtin(name: &'static str) -> Value {
    Value::Builtin(Rc::new(Builtin { name }))
}

const SECS_PER_DAY: i64 = 86_400;
const US_PER_SEC: i64 = 1_000_000;
const US_PER_DAY: i64 = SECS_PER_DAY * US_PER_SEC;

// ---------------------------------------------------------------------------
// calendar arithmetic
// ---------------------------------------------------------------------------

/// Days since 1970-01-01 for a proleptic Gregorian date. Month lengths and leap
/// years are folded into the day-of-year formula, so no table is needed.
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let mp = if m > 2 { m - 3 } else { m + 9 }; // [0, 11]
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The inverse of `days_from_civil`.
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// The nine-field `struct_time` CPython returns from `time.localtime` and
/// `time.gmtime`: `(year, month, day, hour, minute, second, weekday, yday, dst)`.
/// It is a plain tuple here, so slicing and indexing both behave.
/// The field names `time.struct_time` exposes, in the order the tuple indexes
/// them.
pub const STRUCT_TIME_FIELDS: &[&str] = &[
    "tm_year", "tm_mon", "tm_mday", "tm_hour", "tm_min", "tm_sec", "tm_wday", "tm_yday", "tm_isdst",
];

/// `time.struct_time`: a nine-field record that indexes like a tuple and also
/// answers its fields by name.
fn struct_time_class(interp: &mut Interp) -> Result<Rc<Class>, NyxError> {
    if let Some(c) = interp.struct_time_class.borrow().clone() {
        return Ok(c);
    }
    // The record indexes, iterates and compares like the tuple it is, so the
    // sequence protocol forwards to the values it carries.
    let members: &[(&str, &str)] = &[
        (
            "__getitem__",
            "def __getitem__(self, i): return __st_getitem(self, i)",
        ),
        ("__len__", "def __len__(self): return __st_len(self)"),
        ("__iter__", "def __iter__(self): return iter(self._values)"),
        (
            "__eq__",
            "def __eq__(self, other): return __st_eq(self, other)",
        ),
        ("__hash__", "def __hash__(self): return hash(self._values)"),
        (
            "__repr__",
            "def __repr__(self): return __st_repr(self._values)",
        ),
        (
            "__str__",
            "def __str__(self): return __st_repr(self._values)",
        ),
    ];
    let mut attrs = std::collections::HashMap::new();
    let mut order = Vec::new();
    for (member, src) in members {
        attrs.insert(
            member.to_string(),
            crate::dataclasses::compile(src, member)?,
        );
        order.push(member.to_string());
    }
    let class = interp.make_class_full(
        "struct_time",
        Vec::new(),
        attrs,
        Some("time.struct_time".to_string()),
        Vec::new(),
        Vec::new(),
        order,
    )?;
    let Value::Class(c) = class else {
        return Err(NyxError::runtime_error("cannot build time.struct_time"));
    };
    *interp.struct_time_class.borrow_mut() = Some(Rc::clone(&c));
    Ok(c)
}

pub fn struct_time(interp: &mut Interp, secs: f64, local: bool) -> Result<Value, NyxError> {
    let total = secs.floor() as i64;
    // The offset is taken from the OS for the instant in question, so the tuple
    // describes local time rather than UTC plus a guessed offset.
    let offset = if local { local_offset(secs) } else { 0 };
    let shifted = total + offset as i64;
    let days = shifted.div_euclid(SECS_PER_DAY);
    let rem = shifted.rem_euclid(SECS_PER_DAY);
    let (y, m, d) = civil_from_days(days);
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    // 1970-01-01 was a Thursday, so Thursday is 3 in Python's Monday-zero week.
    let weekday = (days + 3).rem_euclid(7);
    let yday = days - days_from_civil(y, 1, 1) + 1;
    let dst = if is_dst(y, m, d, local) { 1 } else { 0 };
    let fields = vec![
        Value::Int(y),
        Value::Int(m),
        Value::Int(d),
        Value::Int(hour),
        Value::Int(minute),
        Value::Int(second),
        Value::Int(weekday),
        Value::Int(yday),
        Value::Int(dst),
    ];
    // The record indexes like a tuple and answers its fields by name, so it
    // carries the values under both spellings.
    let class = struct_time_class(interp)?;
    let mut pairs: Vec<(&str, Value)> = Vec::new();
    for (field, value) in STRUCT_TIME_FIELDS.iter().zip(fields.iter()) {
        pairs.push((field, value.clone()));
    }
    let instance = new_instance(class, pairs);
    if let Value::Instance(inst) = &instance {
        inst.borrow_mut()
            .attrs.borrow_mut().insert_str("_values", Value::tuple(fields));
    }
    Ok(instance)
}

/// The offset and name a timezone instance carries.
///
/// The offset is whole seconds; `_name` is either a string or `None`, which is
/// how a zone with no explicit name reports a generated one.
fn tz_fields(v: Option<&Value>) -> (i64, Option<String>) {
    let Some(Value::Instance(inst)) = v else {
        return (0, None);
    };
    let b = inst.borrow();
    let offset = match b.attrs.borrow().get_str("_offset") {
        Some(Value::Int(o)) => o,
        _ => 0,
    };
    let name = match b.attrs.borrow().get_str("_name") {
        Some(Value::Str(s)) => Some(s.to_string()),
        _ => None,
    };
    (offset, name)
}

/// What a timezone prints as: the given name, else `UTC±HH:MM`.
/// A type name the way CPython's argument errors spell it.
///
/// `None` and `True` report as `None` and `bool` rather than as the type
/// object's name, because the message names the value's kind.
fn type_label(v: &Value) -> String {
    match v {
        Value::None => "None".to_string(),
        _ => v.type_name().into_owned(),
    }
}

fn tz_label(offset: i64, name: Option<&str>) -> String {
    if let Some(n) = name {
        return n.to_string();
    }
    if offset == 0 {
        return "UTC".to_string();
    }
    let sign = if offset < 0 { '-' } else { '+' };
    let off = offset.abs();
    format!("UTC{}{:02}:{:02}", sign, off / 3600, (off % 3600) / 60)
}

/// Build the `time.struct_time` a `timetuple()` call reports.
///
/// A `date` has no clock of its own, so its hour, minute and second are zero;
/// a `datetime` keeps the ones it was built with.
fn struct_time_from_fields(
    interp: &mut Interp,
    f: &Fields,
    with_clock: bool,
) -> Result<Value, NyxError> {
    let (hh, mi, ss) = if with_clock {
        (f.hh, f.mi, f.ss)
    } else {
        (0, 0, 0)
    };
    let fields = vec![
        Value::Int(f.y),
        Value::Int(f.mo),
        Value::Int(f.d),
        Value::Int(hh),
        Value::Int(mi),
        Value::Int(ss),
        Value::Int((ordinal(f) + 3).rem_euclid(7)),
        Value::Int(ordinal(f) - days_from_civil(f.y, 1, 1) + 1),
        Value::Int(-1),
    ];
    let class = struct_time_class(interp)?;
    let mut pairs: Vec<(&str, Value)> = Vec::new();
    for (field, value) in STRUCT_TIME_FIELDS.iter().zip(fields.iter()) {
        pairs.push((field, value.clone()));
    }
    let instance = new_instance(class, pairs);
    if let Value::Instance(inst) = &instance {
        inst.borrow_mut()
            .attrs.borrow_mut().insert_str("_values", Value::tuple(fields));
    }
    Ok(instance)
}

/// The local UTC offset in seconds for an instant, ignoring the sub-second part.
fn local_offset(_secs: f64) -> i32 {
    // The runtime has no timezone database, so local time is UTC. Recorded as a
    // deviation rather than guessed: a wrong offset is worse than an honest one.
    0
}

fn is_dst(_y: i64, _m: i64, _d: i64, _local: bool) -> bool {
    false
}

/// `time.strftime`, over the same nine-field tuple `struct_time` produces.
pub fn time_strftime(fmt: &str, stamp: &[Value]) -> String {
    let field = |i: usize| -> i64 {
        match stamp.get(i) {
            Some(Value::Int(n)) => *n,
            _ => 0,
        }
    };
    let (y, mo, d) = (field(0), field(1), field(2));
    let (h, mi, s) = (field(3), field(4), field(5));
    let (wday, yday) = (field(6), field(7));
    const NAMES: [&str; 7] = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ];
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let mut out = String::new();
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&format!("{:04}", y)),
            Some('y') => out.push_str(&format!("{:02}", y.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{:02}", mo)),
            Some('d') => out.push_str(&format!("{:02}", d)),
            Some('H') => out.push_str(&format!("{:02}", h)),
            Some('I') => {
                let twelve = if h % 12 == 0 { 12 } else { h % 12 };
                out.push_str(&format!("{:02}", twelve));
            }
            Some('M') => out.push_str(&format!("{:02}", mi)),
            Some('S') => out.push_str(&format!("{:02}", s)),
            Some('j') => out.push_str(&format!("{:03}", yday)),
            Some('f') => out.push_str("000000"),
            Some('p') => out.push_str(if h < 12 { "AM" } else { "PM" }),
            Some('a') => out.push_str(&NAMES[(wday.rem_euclid(7)) as usize][..3]),
            Some('A') => out.push_str(NAMES[(wday.rem_euclid(7)) as usize]),
            Some('b') => out.push_str(&MONTHS[(mo - 1).clamp(0, 11) as usize][..3]),
            Some('B') => out.push_str(MONTHS[(mo - 1).clamp(0, 11) as usize]),
            // `%c`, `%x` and `%X` are the locale's date and time spellings; the
            // C locale is the only one this runtime has.
            Some('c') => out.push_str(&time_strftime("%a %b %e %H:%M:%S %Y", stamp)),
            Some('x') => out.push_str(&time_strftime("%m/%d/%y", stamp)),
            Some('X') => out.push_str(&time_strftime("%H:%M:%S", stamp)),
            // `%U` and `%W` count whole weeks, Sunday- and Monday-based
            // respectively, before the day in question.
            Some('U') => out.push_str(&format!("{:02}", week_number(wday, yday, 0))),
            Some('W') => out.push_str(&format!("{:02}", week_number(wday, yday, 1))),
            Some('e') => out.push_str(&format!("{:2}", d)),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

/// `time.mktime`: the seconds since the epoch for a nine-field tuple.
pub fn mktime(stamp: &[Value]) -> f64 {
    let field = |i: usize| -> i64 {
        match stamp.get(i) {
            Some(Value::Int(n)) => *n,
            _ => 0,
        }
    };
    let days = days_from_civil(field(0), field(1), field(2));
    (days * SECS_PER_DAY + field(3) * 3600 + field(4) * 60 + field(5)) as f64
}

/// The whole weeks before `yday` in a year that starts on weekday `first`.
fn week_number(wday: i64, yday: i64, first: i64) -> i64 {
    // The weekday of January 1st, derived from the day's own weekday and its
    // position in the year.
    let jan1 = (wday - (yday - 1)).rem_euclid(7);
    ((yday - 1) + (jan1 - first).rem_euclid(7)) / 7
}

fn is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// `date.__init__` validation, with CPython's wording.
fn check_date(y: i64, m: i64, d: i64) -> Result<(), NyxError> {
    if !(1..=9999).contains(&y) {
        return Err(NyxError::value_error(format!("year {} is out of range", y)));
    }
    if !(1..=12).contains(&m) {
        return Err(NyxError::value_error(format!(
            "month must be in 1..12, not {}",
            m
        )));
    }
    let limit = days_in_month(y, m);
    if d < 1 || d > limit {
        return Err(NyxError::value_error(format!(
            "day {} must be in range 1..{} for month {} in year {}",
            d, limit, m, y
        )));
    }
    Ok(())
}

const WEEKDAY_NAMES: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];
const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

// ---------------------------------------------------------------------------
// field access
// ---------------------------------------------------------------------------

fn int_field(attrs: &Rc<RefCell<Dict>>, key: &str) -> i64 {
    match attrs.borrow().get_str(key) {
        Some(Value::Int(n)) => n,
        _ => 0,
    }
}

struct Fields {
    fold: i64,
    y: i64,
    mo: i64,
    d: i64,
    hh: i64,
    mi: i64,
    ss: i64,
    us: i64,
    /// UTC offset in seconds; `None` for a naive value.
    off: Option<i64>,
    /// The `tzinfo` object the value carries, so `dt.tzinfo` hands back the
    /// very instance the caller passed instead of a copy.
    tz: Option<Value>,
}

fn fields(inst: &Instance) -> Fields {
    let a = &inst.attrs;
    let table = a.borrow();
    // A `timedelta` keeps one signed microsecond count under `_tdus`; every
    // other type keeps a `_us` microsecond field. Reading the count here lets
    // the arithmetic arms share one accessor.
    if let Some(Value::Int(total)) = table.get_str("_tdus") {
        return Fields {
            fold: 0,
            y: 0,
            mo: 0,
            d: 0,
            hh: 0,
            mi: 0,
            ss: 0,
            us: total,
            off: None,
            tz: None,
        };
    }
    Fields {
        fold: int_field(a, "_fold"),
        y: int_field(a, "_y"),
        mo: int_field(a, "_mo"),
        d: int_field(a, "_d"),
        hh: int_field(a, "_hh"),
        mi: int_field(a, "_mi"),
        ss: int_field(a, "_ss"),
        us: int_field(a, "_us"),
        off: match table.get_str("_off") {
            Some(Value::Int(n)) => Some(n),
            _ => None,
        },
        tz: table.get_str("_tzinfo"),
    }
}

fn ordinal(f: &Fields) -> i64 {
    days_from_civil(f.y, f.mo, f.d)
}

fn iso_date(f: &Fields) -> String {
    format!("{:04}-{:02}-{:02}", f.y, f.mo, f.d)
}

fn iso_time(f: &Fields, timespec_us: bool) -> String {
    let mut out = format!("{:02}:{:02}:{:02}", f.hh, f.mi, f.ss);
    if timespec_us {
        out.push_str(&format!(".{:06}", f.us));
    } else if f.us != 0 {
        out.push_str(&format!(".{:06}", f.us));
    }
    if let Some(off) = f.off {
        out.push_str(&iso_offset(off));
    }
    out
}

// ---------------------------------------------------------------------------
// strftime
// ---------------------------------------------------------------------------

fn strftime(f: &Fields, fmt: &str) -> String {
    let mut out = String::new();
    let mut chars = fmt.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let Some(spec) = chars.next() else {
            out.push('%');
            break;
        };
        let wd = ((ordinal(f) + 3).rem_euclid(7)) as usize; // 1970-01-01 is Thursday
        let yday = ordinal(f) - days_from_civil(f.y, 1, 1) + 1;
        match spec {
            'Y' => out.push_str(&format!("{:04}", f.y)),
            'y' => out.push_str(&format!("{:02}", f.y % 100)),
            'm' => out.push_str(&format!("{:02}", f.mo)),
            'd' => out.push_str(&format!("{:02}", f.d)),
            'H' => out.push_str(&format!("{:02}", f.hh)),
            'I' => {
                let h12 = if f.hh % 12 == 0 { 12 } else { f.hh % 12 };
                out.push_str(&format!("{:02}", h12));
            }
            'M' => out.push_str(&format!("{:02}", f.mi)),
            'S' => out.push_str(&format!("{:02}", f.ss)),
            'f' => out.push_str(&format!("{:06}", f.us)),
            'p' => out.push_str(if f.hh < 12 { "AM" } else { "PM" }),
            'j' => out.push_str(&format!("{:03}", yday)),
            'A' => out.push_str(WEEKDAY_NAMES[wd]),
            'a' => out.push_str(&WEEKDAY_NAMES[wd][..3]),
            'B' => out.push_str(MONTH_NAMES[(f.mo - 1) as usize]),
            'b' => out.push_str(&MONTH_NAMES[(f.mo - 1) as usize][..3]),
            'w' => out.push_str(&format!("{}", (wd + 1) % 7)),
            'z' => match f.off {
                Some(off) => {
                    let sign = if off < 0 { '-' } else { '+' };
                    let off = off.abs();
                    out.push_str(&format!(
                        "{}{:02}{:02}",
                        sign,
                        off / 3600,
                        (off % 3600) / 60
                    ));
                }
                None => {}
            },
            'Z' => {}
            '%' => out.push('%'),
            other => {
                out.push('%');
                out.push(other);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// construction
// ---------------------------------------------------------------------------

fn new_instance(class: Rc<Class>, pairs: Vec<(&str, Value)>) -> Value {
    let mut inst = Instance::new(class);
    for (k, v) in pairs {
        inst.attrs.borrow_mut().insert_name(&k, v);
        inst.attr_order.push(k.to_string());
    }
    Value::Instance(Rc::new(RefCell::new(inst)))
}

/// The integer an argument stands for.
///
/// CPython accepts anything with `__index__` here, which is how an `IntEnum`
/// member such as `calendar.Month.MARCH` works as a month number. A value
/// without one contributes 0, matching the leniency this module already had.
fn as_int(interp: &mut Interp, v: Option<&Value>) -> i64 {
    v.map(|v| index_of(interp, v)).unwrap_or(0)
}

fn kw_or(
    interp: &mut Interp,
    kwargs: &[(String, Value)],
    name: &str,
    positional: Option<&Value>,
) -> i64 {
    for (k, v) in kwargs {
        if k == name {
            return index_of(interp, v);
        }
    }
    positional.map(|v| index_of(interp, v)).unwrap_or(0)
}

/// Like `kw_or`, but the positional fallback is already an integer.
fn kw_default(interp: &mut Interp, kwargs: &[(String, Value)], name: &str, default: i64) -> i64 {
    for (k, v) in kwargs {
        if k == name {
            return index_of(interp, v);
        }
    }
    default
}

fn as_int_match(interp: &mut Interp, v: &Value) -> i64 {
    index_of(interp, v)
}

fn index_of(interp: &mut Interp, v: &Value) -> i64 {
    #[allow(clippy::needless_return)]
    match v {
        Value::Int(n) => *n,
        Value::Bool(b) => *b as i64,
        Value::Float(f) => *f as i64,
        Value::None => 0,
        Value::Instance(_) => crate::interp::index_of_value(interp, v).unwrap_or(0),
        _ => 0,
    }
}

// ---------------------------------------------------------------------------
// classes
// ---------------------------------------------------------------------------

/// A member: name, number of positional parameters, and whether it is a
/// property. The generated body forwards to `__dt_<name>`.
const DATE_MEMBERS: &[(&str, usize, bool)] = &[
    ("__init__", 3, false),
    ("year", 0, true),
    ("month", 0, true),
    ("day", 0, true),
    ("isoformat", 0, false),
    ("weekday", 0, false),
    ("isoweekday", 0, false),
    ("toordinal", 0, false),
    ("strftime", 1, false),
    ("replace", 0, false),
    ("timetuple", 0, false),
    ("__add__", 1, false),
    ("__sub__", 1, false),
    ("__eq__", 1, false),
    ("__lt__", 1, false),
    ("__le__", 1, false),
    ("__gt__", 1, false),
    ("__ge__", 1, false),
    ("__hash__", 0, false),
    ("__str__", 0, false),
    ("__repr__", 0, false),
];

const DATETIME_EXTRA: &[(&str, usize, bool)] = &[
    ("__init__", 7, false),
    ("tzinfo", 0, true),
    ("fold", 0, true),
    ("utcoffset", 0, false),
    ("timetz", 0, false),
    ("hour", 0, true),
    ("minute", 0, true),
    ("second", 0, true),
    ("microsecond", 0, true),
    ("date", 0, false),
    ("time", 0, false),
    ("timestamp", 0, false),
    ("isoformat", 1, false),
    ("astimezone", 1, false),
];

const TIME_MEMBERS: &[(&str, usize, bool)] = &[
    ("__init__", 4, false),
    ("tzinfo", 0, true),
    ("fold", 0, true),
    ("utcoffset", 0, false),
    ("hour", 0, true),
    ("minute", 0, true),
    ("second", 0, true),
    ("microsecond", 0, true),
    ("isoformat", 0, false),
    ("strftime", 1, false),
    ("replace", 0, false),
    ("__eq__", 1, false),
    ("__lt__", 1, false),
    ("__hash__", 0, false),
    ("__str__", 0, false),
    ("__repr__", 0, false),
];

const TIMEDELTA_MEMBERS: &[(&str, usize, bool)] = &[
    ("__init__", 3, false),
    ("days", 0, true),
    ("seconds", 0, true),
    ("microseconds", 0, true),
    ("total_seconds", 0, false),
    ("__add__", 1, false),
    ("__sub__", 1, false),
    ("__neg__", 0, false),
    ("__mul__", 1, false),
    ("__truediv__", 1, false),
    ("__eq__", 1, false),
    ("__lt__", 1, false),
    ("__le__", 1, false),
    ("__gt__", 1, false),
    ("__ge__", 1, false),
    ("__hash__", 0, false),
    ("__str__", 0, false),
    ("__repr__", 0, false),
];

/// Parameters whose default is `0`, so `timedelta(days=1)` and `time()` work.
const OPTIONAL: &[(&str, &str, &str)] = &[
    ("timedelta_init", "a, b, c", "0, 0, 0"),
    ("time_init", "a, b, c, d", "0, 0, 0, 0"),
    ("datetime_init", "d, e, f, g", "0, 0, 0, 0"),
    // `datetime.isoformat(sep)` and `date.isoformat()` differ only in whether
    // the separator may be supplied.
    ("datetime_isoformat", "a", "'T'"),
    // `datetime.astimezone(tz=None)` converts to local time by default.
    ("datetime_astimezone", "a", "None"),
    // `timezone(timedelta, name=None)` names the zone optionally, and the
    // sentinel keeps `timezone(td, None)` an error rather than an omission.
    ("timezone_init", "b", "_DC_MISSING"),
];

fn member_source(kind: &str, member: &str, arity: usize) -> String {
    let stem = member.trim_start_matches("__").trim_end_matches("__");
    let names = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"];
    // A constructor's trailing fields default to 0, the way CPython's
    // `timedelta(days=1)` and `time()` read. The default belongs on the
    // parameter; the body forwards the parameter by name, so a caller's value
    // is never replaced by the declaration's.
    let optional: Vec<(String, String)> = OPTIONAL
        .iter()
        .find(|(k, _, _)| *k == format!("{}_{}", kind, stem))
        .map(|(_, names, values)| {
            names
                .split(", ")
                .zip(values.split(", "))
                .map(|(n, v)| (n.to_string(), v.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let params: Vec<String> = names[..arity]
        .iter()
        .map(|n| match optional.iter().find(|(name, _)| name == n) {
            Some((_, value)) => format!("{}={}", n, value),
            None => (*n).to_string(),
        })
        .collect();
    let sep = if params.is_empty() {
        String::new()
    } else {
        format!(", {}", params.join(", "))
    };
    let var_kw = member == "replace" || member == "__init__";
    let suffix = if var_kw { ", **kw" } else { "" };
    let mut forward = if arity == 0 {
        String::new()
    } else {
        format!(", {}", names[..arity].join(", "))
    };
    if var_kw {
        forward.push_str(", **kw");
    }
    format!(
        "def {}(self{}{}): return __dt_{}_{}(self{})",
        member, sep, suffix, kind, stem, forward
    )
}

fn build_class(
    interp: &mut Interp,
    name: &str,
    qualname: &str,
    members: &[(&str, usize, bool)],
) -> Result<Rc<Class>, NyxError> {
    let mut attrs = std::collections::HashMap::new();
    let mut order = Vec::new();
    for (member, arity, is_property) in members {
        let src = member_source(name, member, *arity);
        let func = crate::dataclasses::compile(&src, member)?;
        let value = if *is_property {
            Value::Property(Rc::new(crate::value::Property {
                fget: Some(func),
                fset: None,
                fdel: None,
            }))
        } else {
            func
        };
        attrs.insert(member.to_string(), value);
        order.push(member.to_string());
    }
    let class = interp.make_class_full(
        name,
        Vec::new(),
        attrs,
        Some(qualname.to_string()),
        Vec::new(),
        Vec::new(),
        order,
    )?;
    let Value::Class(c) = class else {
        return Err(NyxError::runtime_error("cannot build a datetime class"));
    };
    Ok(c)
}

fn date_class(interp: &mut Interp) -> Result<Rc<Class>, NyxError> {
    if let Some(c) = interp.date_class.borrow().clone() {
        return Ok(c);
    }
    let c = build_class(interp, "date", "datetime.date", DATE_MEMBERS)?;
    *interp.date_class.borrow_mut() = Some(Rc::clone(&c));
    Ok(c)
}

fn timezone_class(interp: &mut Interp) -> Result<Rc<Class>, NyxError> {
    if let Some(c) = interp.timezone_class.borrow().clone() {
        return Ok(c);
    }
    // A timezone records its offset in `_offset` seconds and its name in
    // `_name`, which is what `utcoffset`, `tzname` and the repr read.
    let members: &[(&str, usize, bool)] = &[("__init__", 2, false)];
    let c = build_class(interp, "timezone", "datetime.timezone", members)?;
    for (member, src) in [
        (
            "__repr__",
            "def __repr__(self): return __dt_tz_repr(self, True)",
        ),
        (
            "__str__",
            "def __str__(self): return __dt_tz_repr(self, False)",
        ),
        (
            "utcoffset",
            "def utcoffset(self, dt=None): return __dt_tz_utcoffset(self)",
        ),
        (
            "tzname",
            "def tzname(self, dt=None): return __dt_tz_tzname(self)",
        ),
        (
            "__eq__",
            "def __eq__(self, other): return __dt_tz_eq(self, other)",
        ),
        ("__hash__", "def __hash__(self): return __dt_tz_hash(self)"),
    ] {
        let func = crate::dataclasses::compile(src, member)?;
        c.attrs.borrow_mut().insert(member.to_string(), func);
    }
    // `utc` is a real instance carrying a zero offset, so it prints as `UTC`
    // and its `__class__` is `timezone` rather than a bare name.
    let utc = new_instance(Rc::clone(&c), vec![("_offset", Value::Int(0))]);
    c.attrs.borrow_mut().insert("utc".to_string(), utc);
    *interp.timezone_class.borrow_mut() = Some(Rc::clone(&c));
    Ok(c)
}

fn datetime_class(interp: &mut Interp) -> Result<Rc<Class>, NyxError> {
    if let Some(c) = interp.datetime_class.borrow().clone() {
        return Ok(c);
    }
    let mut members: Vec<(&str, usize, bool)> = DATE_MEMBERS.to_vec();
    for extra in DATETIME_EXTRA {
        match members.iter_mut().find(|(n, _, _)| n == &extra.0) {
            Some(slot) => *slot = *extra,
            None => members.push(*extra),
        }
    }
    let c = build_class(interp, "datetime", "datetime.datetime", &members)?;
    *interp.datetime_class.borrow_mut() = Some(Rc::clone(&c));
    Ok(c)
}

fn time_class(interp: &mut Interp) -> Result<Rc<Class>, NyxError> {
    if let Some(c) = interp.time_class.borrow().clone() {
        return Ok(c);
    }
    let c = build_class(interp, "time", "datetime.time", TIME_MEMBERS)?;
    *interp.time_class.borrow_mut() = Some(Rc::clone(&c));
    Ok(c)
}

fn timedelta_class(interp: &mut Interp) -> Result<Rc<Class>, NyxError> {
    if let Some(c) = interp.timedelta_class.borrow().clone() {
        return Ok(c);
    }
    let c = build_class(interp, "timedelta", "datetime.timedelta", TIMEDELTA_MEMBERS)?;
    *interp.timedelta_class.borrow_mut() = Some(Rc::clone(&c));
    Ok(c)
}

// ---------------------------------------------------------------------------
// dispatch
// ---------------------------------------------------------------------------

fn timedelta_order(name: &str) -> Option<std::cmp::Ordering> {
    match name {
        "__lt__" => Some(std::cmp::Ordering::Less),
        "__le__" => Some(std::cmp::Ordering::Less),
        "__gt__" => Some(std::cmp::Ordering::Greater),
        "__ge__" => Some(std::cmp::Ordering::Greater),
        _ => None,
    }
}

/// The `__dt_*` built-ins the generated method bodies call.
pub fn call(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let Some(rest) = name.strip_prefix("__dt_") else {
        return None;
    };
    let Some((kind, member)) = rest.split_once('_') else {
        return None;
    };
    let recv = args.first()?.clone();
    let Value::Instance(ref inst) = recv else {
        return None;
    };
    let f = fields(&inst.borrow());
    let r = match (kind, member) {
        // ---- construction ----
        ("date", "init") => {
            let y = kw_or(interp, kwargs, "year", args.get(1));
            let mo = kw_or(interp, kwargs, "month", args.get(2));
            let d = kw_or(interp, kwargs, "day", args.get(3));
            if let Err(e) = check_date(y, mo, d) {
                return Some(Err(e));
            }
            let mut b = inst.borrow_mut();
            b.attrs.borrow_mut().insert_str("_y", Value::Int(y));
            b.attrs.borrow_mut().insert_str("_mo", Value::Int(mo));
            b.attrs.borrow_mut().insert_str("_d", Value::Int(d));
            Ok(Value::None)
        }
        ("datetime", "init") => {
            let y = kw_or(interp, kwargs, "year", args.get(1));
            let mo = kw_or(interp, kwargs, "month", args.get(2));
            let d = kw_or(interp, kwargs, "day", args.get(3));
            let hh = kw_or(interp, kwargs, "hour", args.get(4));
            let mi = kw_or(interp, kwargs, "minute", args.get(5));
            let ss = kw_or(interp, kwargs, "second", args.get(6));
            let us = kw_or(interp, kwargs, "microsecond", args.get(7));
            if let Err(e) = check_date(y, mo, d) {
                return Some(Err(e));
            }
            // `tzinfo` names the zone the wall clock is expressed in; a
            // `timezone` records its offset directly, and the instant is that
            // offset away from the wall clock.
            if let Err(e) = attach_tz(inst, kw_value(kwargs, "tzinfo")) {
                return Some(Err(e));
            }
            let fold = kw_default(interp, kwargs, "fold", 0);
            let mut b = inst.borrow_mut();
            b.attrs.borrow_mut().insert_str("_fold", Value::Int(fold));
            for (k, v) in [
                ("_y", y),
                ("_mo", mo),
                ("_d", d),
                ("_hh", hh),
                ("_mi", mi),
                ("_ss", ss),
                ("_us", us),
            ] {
                b.attrs.borrow_mut().insert_name(&k, Value::Int(v));
            }
            Ok(Value::None)
        }
        ("time", "init") => {
            let hh = kw_or(interp, kwargs, "hour", args.get(1));
            let mi = kw_or(interp, kwargs, "minute", args.get(2));
            let ss = kw_or(interp, kwargs, "second", args.get(3));
            let us = kw_or(interp, kwargs, "microsecond", args.get(4));
            if let Err(e) = attach_tz(inst, kw_value(kwargs, "tzinfo")) {
                return Some(Err(e));
            }
            let fold = kw_default(interp, kwargs, "fold", 0);
            let mut b = inst.borrow_mut();
            b.attrs.borrow_mut().insert_str("_fold", Value::Int(fold));
            for (k, v) in [("_hh", hh), ("_mi", mi), ("_ss", ss), ("_us", us)] {
                b.attrs.borrow_mut().insert_name(&k, Value::Int(v));
            }
            Ok(Value::None)
        }
        ("timedelta", "init") => {
            // CPython normalises every keyword onto one microsecond count, and
            // the longer units are not positional, so a call may name any
            // subset of them.
            let mut total = 0i64;
            for (k, v) in kwargs {
                let n = as_int_match(interp, v);
                total += match k.as_str() {
                    "weeks" => n * 7 * US_PER_DAY,
                    "days" => n * US_PER_DAY,
                    "hours" => n * 3600 * US_PER_SEC,
                    "minutes" => n * 60 * US_PER_SEC,
                    "seconds" => n * US_PER_SEC,
                    "milliseconds" => n * 1000,
                    "microseconds" => n,
                    _ => 0,
                };
            }
            total += as_int(interp, args.get(1)) * US_PER_DAY
                + as_int(interp, args.get(2)) * US_PER_SEC
                + as_int(interp, args.get(3));

            let mut b = inst.borrow_mut();
            b.attrs.borrow_mut().insert_str("_tdus", Value::Int(total));
            Ok(Value::None)
        }
        // ---- date ----
        ("date", "year") => Ok(Value::Int(f.y)),
        ("date", "month") => Ok(Value::Int(f.mo)),
        ("date", "day") => Ok(Value::Int(f.d)),
        ("date", "isoformat") => Ok(Value::str(&iso_date(&f))),
        ("date", "weekday") => Ok(Value::Int((ordinal(&f) + 3).rem_euclid(7))),
        ("date", "isoweekday") => Ok(Value::Int((ordinal(&f) + 3).rem_euclid(7) + 1)),
        ("date", "toordinal") => Ok(Value::Int(ordinal(&f) + 719_163)),
        ("date", "strftime") => match args.get(1) {
            Some(Value::Str(s)) => Ok(Value::str(&strftime(&f, s))),
            _ => Err(NyxError::type_error("strftime() argument must be str")),
        },
        // `timetuple` reports a `time.struct_time` rather than a plain tuple,
        // so the fields are reachable by name as well as by index. The `date`
        // form has no clock, and a `datetime` overrides it to keep its own.
        ("date", "timetuple") => struct_time_from_fields(interp, &f, false),
        ("date", "replace") => {
            let y = kw_default(interp, kwargs, "year", f.y);
            let mo = kw_default(interp, kwargs, "month", f.mo);
            let d = kw_default(interp, kwargs, "day", f.d);
            if let Err(e) = check_date(y, mo, d) {
                return Some(Err(e));
            }
            let class = date_class(interp).unwrap();
            Ok(new_instance(
                class,
                vec![
                    ("_y", Value::Int(y)),
                    ("_mo", Value::Int(mo)),
                    ("_d", Value::Int(d)),
                ],
            ))
        }
        ("date", "add") => match args.get(1) {
            Some(Value::Instance(d)) => {
                let us = match d.borrow().attrs.borrow().get_str("_tdus") {
                    Some(Value::Int(n)) => n,
                    _ => return Some(Err(NyxError::type_error("can only add timedelta"))),
                };
                let total = ordinal(&f) * US_PER_DAY + us;
                let day = total.div_euclid(US_PER_DAY);
                let (y, mo, d) = civil_from_days(day);
                let class = date_class(interp).unwrap();
                Ok(new_instance(
                    class,
                    vec![
                        ("_y", Value::Int(y)),
                        ("_mo", Value::Int(mo)),
                        ("_d", Value::Int(d)),
                    ],
                ))
            }
            _ => Err(NyxError::type_error("can only add timedelta")),
        },
        ("date", "sub") => match args.get(1) {
            Some(Value::Instance(d)) => {
                let t = d.borrow();
                if let Some(Value::Int(us)) = t.attrs.borrow().get_str("_tdus") {
                    let total = ordinal(&f) * US_PER_DAY - us;
                    let day = total.div_euclid(US_PER_DAY);
                    let (y, mo, dd) = civil_from_days(day);
                    let class = date_class(interp).unwrap();
                    return Some(Ok(new_instance(
                        class,
                        vec![
                            ("_y", Value::Int(y)),
                            ("_mo", Value::Int(mo)),
                            ("_d", Value::Int(dd)),
                        ],
                    )));
                }
                let other = fields(&t);
                let class = timedelta_class(interp).unwrap();
                Ok(new_instance(
                    class,
                    vec![(
                        "_us",
                        Value::Int((ordinal(&f) - ordinal(&other)) * US_PER_DAY),
                    )],
                ))
            }
            _ => Err(NyxError::type_error("unsupported operand type")),
        },
        ("date", "eq") => Ok(Value::Bool(match args.get(1) {
            Some(Value::Instance(o)) => {
                let g = fields(&o.borrow());
                (f.y, f.mo, f.d) == (g.y, g.mo, g.d)
            }
            _ => false,
        })),
        ("date", "lt" | "le" | "gt" | "ge") => Ok(Value::Bool(match args.get(1) {
            Some(Value::Instance(o)) => {
                let g = fields(&o.borrow());
                let a = (f.y, f.mo, f.d);
                let b = (g.y, g.mo, g.d);
                match member {
                    "lt" => a < b,
                    "le" => a <= b,
                    "gt" => a > b,
                    _ => a >= b,
                }
            }
            _ => false,
        })),
        ("date", "hash") => Ok(Value::Int(ordinal(&f) << 3)),
        ("date", "str") => Ok(Value::str(&iso_date(&f))),
        ("date", "repr") => Ok(Value::str(&format!(
            "datetime.date({}, {}, {})",
            f.y, f.mo, f.d
        ))),
        // ---- datetime ----
        ("datetime", "hour") => Ok(Value::Int(f.hh)),
        ("datetime", "minute") => Ok(Value::Int(f.mi)),
        ("datetime", "second") => Ok(Value::Int(f.ss)),
        ("datetime", "microsecond") => Ok(Value::Int(f.us)),
        ("datetime", "date") => {
            let class = date_class(interp).unwrap();
            Ok(new_instance(
                class,
                vec![
                    ("_y", Value::Int(f.y)),
                    ("_mo", Value::Int(f.mo)),
                    ("_d", Value::Int(f.d)),
                ],
            ))
        }
        ("datetime", "time") => {
            let class = time_class(interp).unwrap();
            Ok(new_instance(
                class,
                vec![
                    ("_hh", Value::Int(f.hh)),
                    ("_mi", Value::Int(f.mi)),
                    ("_ss", Value::Int(f.ss)),
                    ("_us", Value::Int(f.us)),
                ],
            ))
        }
        ("datetime", "isoformat") => {
            let sep = match args.get(1) {
                Some(Value::Str(s)) => s.to_string(),
                _ => "T".to_string(),
            };
            Ok(Value::str(&format!(
                "{}{}{}",
                iso_date(&f),
                sep,
                iso_time(&f, false)
            )))
        }
        ("datetime", "tzinfo") => Ok(f.tz.clone().unwrap_or(Value::None)),
        ("datetime", "fold") => Ok(Value::Int(f.fold)),
        ("datetime", "utcoffset") => match f.off {
            Some(off) => Ok(new_timedelta(interp, off * US_PER_SEC)),
            None => Ok(Value::None),
        },
        // `timetz` keeps the clock and the zone but drops the date.
        ("datetime", "timetz") => {
            let class = time_class(interp).unwrap();
            let mut pairs = vec![
                ("_hh", Value::Int(f.hh)),
                ("_mi", Value::Int(f.mi)),
                ("_ss", Value::Int(f.ss)),
                ("_us", Value::Int(f.us)),
            ];
            if let Some(tz) = &f.tz {
                pairs.push(("_tzinfo", tz.clone()));
            }
            if let Some(off) = f.off {
                pairs.push(("_off", Value::Int(off)));
            }
            Ok(new_instance(class, pairs))
        }
        ("datetime", "timestamp") => {
            let secs = ordinal(&f) * SECS_PER_DAY + f.hh * 3600 + f.mi * 60 + f.ss;
            Ok(Value::Float(
                secs as f64 + f.us as f64 / 1_000_000.0 - f.off.unwrap_or(0) as f64,
            ))
        }
        ("datetime", "timetuple") => struct_time_from_fields(interp, &f, true),
        ("datetime", "strftime") => match args.get(1) {
            Some(Value::Str(s)) => Ok(Value::str(&strftime(&f, s))),
            _ => Err(NyxError::type_error("strftime() argument must be str")),
        },
        ("datetime", "weekday") => Ok(Value::Int((ordinal(&f) + 3).rem_euclid(7))),
        // `isoweekday` is `weekday` shifted so Monday is 1 rather than 0.
        ("datetime", "isoweekday") => Ok(Value::Int((ordinal(&f) + 3).rem_euclid(7) + 1)),
        ("datetime", "year") => Ok(Value::Int(f.y)),
        ("datetime", "month") => Ok(Value::Int(f.mo)),
        ("datetime", "day") => Ok(Value::Int(f.d)),
        ("datetime", "replace") => {
            let y = kw_default(interp, kwargs, "year", f.y);
            let mo = kw_default(interp, kwargs, "month", f.mo);
            let d = kw_default(interp, kwargs, "day", f.d);
            let hh = kw_default(interp, kwargs, "hour", f.hh);
            let mi = kw_default(interp, kwargs, "minute", f.mi);
            let ss = kw_default(interp, kwargs, "second", f.ss);
            let us = kw_default(interp, kwargs, "microsecond", f.us);
            if let Err(e) = check_date(y, mo, d) {
                return Some(Err(e));
            }
            let class = datetime_class(interp).unwrap();
            let built = new_instance(
                class,
                vec![
                    ("_y", Value::Int(y)),
                    ("_mo", Value::Int(mo)),
                    ("_d", Value::Int(d)),
                    ("_hh", Value::Int(hh)),
                    ("_mi", Value::Int(mi)),
                    ("_ss", Value::Int(ss)),
                    ("_us", Value::Int(us)),
                ],
            );
            // A new wall clock keeps the old zone unless `replace` was told
            // otherwise, which is the one field a caller can drop.
            let tz = match kw_value(kwargs, "tzinfo") {
                Some(v) => v,
                None => f.tz.clone().unwrap_or(Value::None),
            };
            if let Value::Instance(inst) = &built {
                if let Err(e) = attach_tz(inst, Some(tz)) {
                    return Some(Err(e));
                }
            }
            Ok(built)
        }
        // `astimezone` renders the same instant in another zone. With no
        // argument the zone is local time, which this runtime documents as
        // UTC because it has no timezone database.
        ("datetime", "astimezone") => {
            let target = args.get(1).cloned();
            let off = match &target {
                Some(Value::Instance(obj)) => match obj.borrow().attrs.borrow().get_str("_offset") {
                    Some(Value::Int(n)) => n,
                    _ => local_offset(0.0) as i64,
                },
                Some(Value::None) | None => local_offset(0.0) as i64,
                Some(other) => {
                    return Some(Err(NyxError::type_error(format!(
                        "tzinfo argument must be None or of a tzinfo subclass, not type '{}'",
                        other.type_name()
                    ))))
                }
            };
            let tz = match target {
                Some(Value::Instance(obj)) => Some(Value::Instance(obj)),
                _ => {
                    // The implicit local zone is built so the result carries a
                    // real `tzinfo`, the way an aware value should.
                    match timezone_class(interp) {
                        Ok(class) => Some(new_instance(
                            class,
                            vec![("_offset", Value::Int(off)), ("_name", Value::str("UTC"))],
                        )),
                        Err(e) => return Some(Err(e)),
                    }
                }
            };
            let shifted = datetime_micros(&f) + off * US_PER_SEC;
            let day = shifted.div_euclid(US_PER_DAY);
            let rem = shifted.rem_euclid(US_PER_DAY);
            let (y, mo, d) = civil_from_days(day);
            let secs = rem / US_PER_SEC;
            let class = datetime_class(interp).unwrap();
            let built = new_instance(
                class,
                vec![
                    ("_y", Value::Int(y)),
                    ("_mo", Value::Int(mo)),
                    ("_d", Value::Int(d)),
                    ("_hh", Value::Int(secs / 3600)),
                    ("_mi", Value::Int((secs % 3600) / 60)),
                    ("_ss", Value::Int(secs % 60)),
                    ("_us", Value::Int(rem % US_PER_SEC)),
                ],
            );
            if let Value::Instance(inst) = &built {
                if let Err(e) = attach_tz(inst, tz) {
                    return Some(Err(e));
                }
            }
            Ok(built)
        }
        ("datetime", "add") => match args.get(1) {
            Some(Value::Instance(d)) => {
                let us = match d.borrow().attrs.borrow().get_str("_tdus") {
                    Some(Value::Int(n)) => n,
                    _ => return Some(Err(NyxError::type_error("can only add timedelta"))),
                };
                let total = (ordinal(&f) * US_PER_DAY
                    + f.hh * 3600 * US_PER_SEC
                    + f.mi * 60 * US_PER_SEC
                    + f.ss * US_PER_SEC
                    + f.us)
                    + us;
                Ok(build_datetime(interp, total))
            }
            _ => Err(NyxError::type_error("can only add timedelta")),
        },
        ("datetime", "sub") => match args.get(1) {
            Some(Value::Instance(d)) => {
                let t = d.borrow();
                if let Some(Value::Int(us)) = t.attrs.borrow().get_str("_tdus") {
                    let total = (ordinal(&f) * US_PER_DAY
                        + f.hh * 3600 * US_PER_SEC
                        + f.mi * 60 * US_PER_SEC
                        + f.ss * US_PER_SEC
                        + f.us)
                        - us;
                    return Some(Ok(build_datetime(interp, total)));
                }
                let g = fields(&t);
                let a = datetime_micros(&f);
                let b = datetime_micros(&g);
                let class = timedelta_class(interp).unwrap();
                Ok(new_instance(class, vec![("_tdus", Value::Int(a - b))]))
            }
            _ => Err(NyxError::type_error("unsupported operand type")),
        },
        ("datetime", "eq") => Ok(Value::Bool(match args.get(1) {
            Some(Value::Instance(o)) => {
                let g = fields(&o.borrow());
                // An aware value and a naive one never name the same instant,
                // and comparing them is a plain `False` rather than an error.
                f.off.is_none() == g.off.is_none() && datetime_micros(&g) == datetime_micros(&f)
            }
            _ => false,
        })),
        ("datetime", "lt" | "le" | "gt" | "ge") => match args.get(1) {
            Some(Value::Instance(o)) => {
                let g = fields(&o.borrow());
                if f.off.is_none() != g.off.is_none() {
                    return Some(Err(NyxError::type_error(
                        "can't compare offset-naive and offset-aware datetimes".to_string(),
                    )));
                }
                let (a, b) = (datetime_micros(&f), datetime_micros(&g));
                Ok(Value::Bool(match member {
                    "lt" => a < b,
                    "le" => a <= b,
                    "gt" => a > b,
                    _ => a >= b,
                }))
            }
            _ => Ok(Value::Bool(false)),
        },
        ("datetime", "hash") => Ok(Value::Int(datetime_micros(&f) >> 3)),
        ("datetime", "str") => Ok(Value::str(&format!(
            "{} {}",
            iso_date(&f),
            iso_time(&f, false)
        ))),
        // The repr names the leading fields it always has and then only the
        // trailing ones that are set, the way CPython nests the pairs.
        ("datetime", "repr") => {
            let mut out = format!(
                "datetime.datetime({}, {}, {}, {}, {}",
                f.y, f.mo, f.d, f.hh, f.mi
            );
            if f.us != 0 {
                out.push_str(&format!(", {}, {}", f.ss, f.us));
            } else if f.ss != 0 {
                out.push_str(&format!(", {}", f.ss));
            }
            if let Some(tz) = &f.tz {
                out.push_str(&format!(", tzinfo={}", tz_repr(interp, tz)));
            }
            if f.fold != 0 {
                out.push_str(&format!(", fold={}", f.fold));
            }
            out.push(')');
            Ok(Value::str(&out))
        }
        // ---- time ----
        ("time", "hour") => Ok(Value::Int(f.hh)),
        ("time", "minute") => Ok(Value::Int(f.mi)),
        ("time", "second") => Ok(Value::Int(f.ss)),
        ("time", "microsecond") => Ok(Value::Int(f.us)),
        ("time", "tzinfo") => Ok(f.tz.clone().unwrap_or(Value::None)),
        ("time", "fold") => Ok(Value::Int(f.fold)),
        ("time", "utcoffset") => match f.off {
            Some(off) => Ok(new_timedelta(interp, off * US_PER_SEC)),
            None => Ok(Value::None),
        },
        ("time", "isoformat") => Ok(Value::str(&iso_time(&f, false))),
        ("time", "strftime") => match args.get(1) {
            Some(Value::Str(s)) => Ok(Value::str(&strftime(&f, s))),
            _ => Err(NyxError::type_error("strftime() argument must be str")),
        },
        ("time", "replace") => {
            let hh = kw_default(interp, kwargs, "hour", f.hh);
            let mi = kw_default(interp, kwargs, "minute", f.mi);
            let ss = kw_default(interp, kwargs, "second", f.ss);
            let us = kw_default(interp, kwargs, "microsecond", f.us);
            let class = time_class(interp).unwrap();
            Ok(new_instance(
                class,
                vec![
                    ("_hh", Value::Int(hh)),
                    ("_mi", Value::Int(mi)),
                    ("_ss", Value::Int(ss)),
                    ("_us", Value::Int(us)),
                ],
            ))
        }
        ("time", "eq") => Ok(Value::Bool(match args.get(1) {
            Some(Value::Instance(o)) => {
                let g = fields(&o.borrow());
                (f.hh, f.mi, f.ss, f.us) == (g.hh, g.mi, g.ss, g.us)
            }
            _ => false,
        })),
        ("time", "lt") => Ok(Value::Bool(match args.get(1) {
            Some(Value::Instance(o)) => {
                let g = fields(&o.borrow());
                (f.hh, f.mi, f.ss, f.us) < (g.hh, g.mi, g.ss, g.us)
            }
            _ => false,
        })),
        ("time", "hash") => Ok(Value::Int(
            (f.hh * 3600 + f.mi * 60 + f.ss) * US_PER_SEC + f.us,
        )),
        ("time", "str") => Ok(Value::str(&iso_time(&f, false))),
        ("time", "repr") => Ok(Value::str(&time_repr(interp, &f))),
        // ---- timedelta ----
        ("timedelta", "days") => Ok(Value::Int(f.us.div_euclid(US_PER_DAY))),
        // `seconds` is the non-negative remainder of the day, so a negative
        // duration reports `86400 - |seconds|` rather than a negative count.
        ("timedelta", "seconds") => Ok(Value::Int(
            (f.us.div_euclid(US_PER_SEC)).rem_euclid(SECS_PER_DAY),
        )),
        ("timedelta", "microseconds") => Ok(Value::Int(f.us.rem_euclid(US_PER_SEC))),
        ("timedelta", "total_seconds") => Ok(Value::Float(f.us as f64 / 1_000_000.0)),
        ("timedelta", "add" | "sub") => match args.get(1) {
            Some(Value::Instance(o)) => {
                let us = match o.borrow().attrs.borrow().get_str("_tdus") {
                    Some(Value::Int(n)) => n,
                    _ => return Some(Err(NyxError::type_error("expected timedelta"))),
                };
                let class = timedelta_class(interp).unwrap();
                let total = if member == "add" {
                    f.us + us
                } else {
                    f.us - us
                };
                Ok(new_instance(class, vec![("_tdus", Value::Int(total))]))
            }
            _ => Err(NyxError::type_error("expected timedelta")),
        },
        ("timedelta", "neg") => {
            let class = timedelta_class(interp).unwrap();
            Ok(new_instance(class, vec![("_tdus", Value::Int(-f.us))]))
        }
        ("timedelta", "mul") => {
            let n = match args.get(1) {
                Some(Value::Int(n)) => *n,
                Some(Value::Float(x)) => {
                    let class = timedelta_class(interp).unwrap();
                    return Some(Ok(new_instance(
                        class,
                        vec![("_tdus", Value::Int((f.us as f64 * x) as i64))],
                    )));
                }
                _ => return Some(Err(NyxError::type_error("expected a number"))),
            };
            let class = timedelta_class(interp).unwrap();
            Ok(new_instance(class, vec![("_tdus", Value::Int(f.us * n))]))
        }
        ("timedelta", "truediv") => match args.get(1) {
            Some(Value::Instance(o)) => {
                let us = match o.borrow().attrs.borrow().get_str("_tdus") {
                    Some(Value::Int(n)) => n,
                    _ => return Some(Err(NyxError::type_error("expected timedelta"))),
                };
                if us == 0 {
                    return Some(Err(NyxError::zero_division()));
                }
                Ok(Value::Float(f.us as f64 / us as f64))
            }
            Some(v) => {
                let n = as_int_match(interp, v);
                if n == 0 {
                    return Some(Err(NyxError::zero_division()));
                }
                let class = timedelta_class(interp).unwrap();
                Ok(new_instance(class, vec![("_tdus", Value::Int(f.us / n))]))
            }
            None => Err(NyxError::type_error("expected a number")),
        },
        ("timedelta", "eq") => Ok(Value::Bool(match args.get(1) {
            Some(Value::Instance(o)) => match o.borrow().attrs.borrow().get_str("_tdus") {
                Some(Value::Int(n)) => n == f.us,
                _ => false,
            },
            _ => false,
        })),
        ("timedelta", "lt" | "le" | "gt" | "ge") => Ok(Value::Bool(match args.get(1) {
            Some(Value::Instance(o)) => match o.borrow().attrs.borrow().get_str("_tdus") {
                Some(Value::Int(n)) => match member {
                    "lt" => f.us < n,
                    "le" => f.us <= n,
                    "gt" => f.us > n,
                    _ => f.us >= n,
                },
                _ => false,
            },
            _ => false,
        })),
        ("timedelta", "hash") => Ok(Value::Int(f.us)),
        ("timedelta", "str") => Ok(Value::str(&timedelta_str(f.us))),
        ("timedelta", "repr") => Ok(Value::str(&timedelta_repr(f.us))),
        _ => return None,
    };
    let _ = timedelta_order("");
    Some(r)
}

/// A keyword value by name, if the caller supplied it.
fn kw_value(kwargs: &[(String, Value)], name: &str) -> Option<Value> {
    kwargs
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.clone())
}

/// Record the `tzinfo` a constructor was given.
///
/// The object itself is kept under `_tzinfo` so `dt.tzinfo` hands back the very
/// instance the caller passed, and the offset is derived for the fields, which
/// is what comparisons, `isoformat` and `timestamp` read.
fn attach_tz(inst: &std::cell::RefCell<Instance>, tz: Option<Value>) -> Result<(), NyxError> {
    let mut b = inst.borrow_mut();
    match tz {
        None | Some(Value::None) => {
            b.attrs.borrow_mut().remove_str("_tzinfo");
            b.attrs.borrow_mut().remove_str("_off");
        }
        Some(Value::Instance(obj)) => {
            let off = match obj.borrow().attrs.borrow().get_str("_offset") {
                Some(Value::Int(n)) => n,
                _ => {
                    return Err(NyxError::type_error(
                        "tzinfo argument must be None or of a tzinfo subclass".to_string(),
                    ))
                }
            };
            b.attrs.borrow_mut().insert_str("_tzinfo", Value::Instance(obj));
            b.attrs.borrow_mut().insert_str("_off", Value::Int(off));
        }
        Some(other) => {
            return Err(NyxError::type_error(format!(
                "tzinfo argument must be None or of a tzinfo subclass, not type '{}'",
                other.type_name()
            )))
        }
    }
    Ok(())
}

/// A `timedelta` for a count of microseconds.
fn new_timedelta(interp: &mut Interp, us: i64) -> Value {
    let class = match timedelta_class(interp) {
        Ok(c) => c,
        Err(_) => return Value::None,
    };
    new_instance(class, vec![("_tdus", Value::Int(us))])
}

/// The fixed UTC offset a `tzinfo` instance carries, in seconds.
///
/// A `timezone` records its offset directly; any other object is treated as a
/// zone whose offset this runtime cannot compute, which makes the value aware
/// without a known offset.
fn tz_offset_of(v: Option<&Value>) -> Option<i64> {
    match v {
        Some(Value::Instance(inst)) => match inst.borrow().attrs.borrow().get_str("_offset") {
            Some(Value::Int(n)) => Some(n),
            _ => None,
        },
        _ => None,
    }
}

/// A UTC offset as `isoformat` writes it: `+HH:MM`, or `+HH:MM:SS` when the
/// zone is not a whole number of minutes.
fn iso_offset(off: i64) -> String {
    let sign = if off < 0 { '-' } else { '+' };
    let a = off.abs();
    let (h, m, sec) = (a / 3600, (a % 3600) / 60, a % 60);
    if sec != 0 {
        format!("{}{:02}:{:02}:{:02}", sign, h, m, sec)
    } else {
        format!("{}{:02}:{:02}", sign, h, m)
    }
}

/// The instant a `datetime` names, in microseconds from the epoch.
///
/// An aware value carries its offset, so the instant subtracts it; that is what
/// lets `00:00+00:00` and `01:00+01:00` compare equal. A naive value has no
/// offset and its wall clock is the answer.
fn datetime_micros(f: &Fields) -> i64 {
    ordinal(f) * US_PER_DAY
        + f.hh * 3600 * US_PER_SEC
        + f.mi * 60 * US_PER_SEC
        + f.ss * US_PER_SEC
        + f.us
        - f.off.unwrap_or(0) * US_PER_SEC
}

/// A `datetime`'s wall clock in microseconds, ignoring any offset.
fn wall_micros(f: &Fields) -> i64 {
    ordinal(f) * US_PER_DAY
        + f.hh * 3600 * US_PER_SEC
        + f.mi * 60 * US_PER_SEC
        + f.ss * US_PER_SEC
        + f.us
}

/// `datetime.fromtimestamp(secs, tz=None)`: the fields for a count of seconds
/// since the epoch.
///
/// The fields are computed in UTC and the offset is recorded separately, which
/// is what `tz` changes; a naive result has no offset at all.
fn from_epoch(interp: &mut Interp, secs: i64, tz: Option<&Value>) -> Result<Value, NyxError> {
    let total = secs.saturating_mul(US_PER_SEC);
    let day = total.div_euclid(US_PER_DAY);
    let rem = total.rem_euclid(US_PER_DAY);
    let (y, mo, d) = civil_from_days(day);
    let whole = rem / US_PER_SEC;
    let us = rem % US_PER_SEC;
    let class = datetime_class(interp)?;
    let mut instance = new_instance(
        class,
        vec![
            ("_y", Value::Int(y)),
            ("_mo", Value::Int(mo)),
            ("_d", Value::Int(d)),
            ("_hh", Value::Int(whole / 3600)),
            ("_mi", Value::Int((whole % 3600) / 60)),
            ("_ss", Value::Int(whole % 60)),
            ("_us", Value::Int(us)),
        ],
    );
    // A timezone argument records both the offset the fields are expressed in
    // and the zone object itself, so `tzinfo` and the repr can name it.
    if let Some(offset) = tz.and_then(tz_offset) {
        if let Value::Instance(inst) = &mut instance {
            let mut b = inst.borrow_mut();
            b.attrs.borrow_mut().insert_str("_off", Value::Int(offset));
            if let Some(z) = tz {
                b.attrs.borrow_mut().insert_str("_tzinfo", z.clone());
            }
        }
    }
    Ok(instance)
}

/// The UTC offset a timezone argument records, in seconds.
fn tz_offset(tz: &Value) -> Option<i64> {
    match tz {
        Value::Instance(inst) => match inst.borrow().attrs.borrow().get_str("_offset") {
            Some(Value::Int(off)) => Some(off),
            _ => None,
        },

        _ => None,
    }
}

/// A datetime from a count of microseconds since the epoch.
fn build_datetime(interp: &mut Interp, total: i64) -> Value {
    let day = total.div_euclid(US_PER_DAY);
    let rem = total.rem_euclid(US_PER_DAY);
    let (y, mo, d) = civil_from_days(day);
    let secs = rem / US_PER_SEC;
    let us = rem % US_PER_SEC;
    let class = datetime_class(interp).unwrap();
    new_instance(
        class,
        vec![
            ("_y", Value::Int(y)),
            ("_mo", Value::Int(mo)),
            ("_d", Value::Int(d)),
            ("_hh", Value::Int(secs / 3600)),
            ("_mi", Value::Int((secs % 3600) / 60)),
            ("_ss", Value::Int(secs % 60)),
            ("_us", Value::Int(us)),
        ],
    )
}

/// `timedelta.__str__`: `[D day[s], ]H:MM:SS[.ffffff]`.
/// `time.__repr__` drops trailing zero fields but keeps the ones that are set.
fn time_repr(interp: &mut Interp, f: &Fields) -> String {
    let mut parts = vec![f.hh.to_string(), f.mi.to_string()];
    if f.us != 0 {
        parts.push(f.ss.to_string());
        parts.push(f.us.to_string());
    } else if f.ss != 0 {
        parts.push(f.ss.to_string());
    }
    if let Some(tz) = &f.tz {
        parts.push(format!("tzinfo={}", tz_repr(interp, tz)));
    }
    if f.fold != 0 {
        parts.push(format!("fold={}", f.fold));
    }
    format!("datetime.time({})", parts.join(", "))
}

/// How a zone prints inside a constructor-looking repr: the singleton by name,
/// any other zone by its own repr.
fn tz_repr(interp: &mut Interp, tz: &Value) -> String {
    let utc = interp.timezone_class.borrow().clone();
    if let (Some(class), Value::Instance(inst)) = (utc, tz) {
        if inst.borrow().class.name == class.name {
            let off = match inst.borrow().attrs.borrow().get_str("_offset") {
                Some(Value::Int(n)) => n,
                _ => 0,
            };
            let named = inst.borrow().attrs.borrow().get_str("_name");
            let named = match named {
                Some(Value::Str(s)) => Some(s.to_string()),
                _ => None,
            };
            if off == 0 && named.is_none() {
                return "datetime.timezone.utc".to_string();
            }
            let inner = timedelta_repr(off * US_PER_SEC);
            return match named {
                Some(n) => format!("datetime.timezone({}, '{}')", inner, n),
                None => format!("datetime.timezone({})", inner),
            };
        }
    }
    match crate::builtins::repr_value(interp, tz) {
        Ok(s) => s,
        Err(_) => "tzinfo".to_string(),
    }
}

fn timedelta_str(total: i64) -> String {
    // CPython normalises a timedelta so `seconds` is never negative: the sign
    // belongs to `days`, which is why `-timedelta(days=1, seconds=30)` reads
    // `-2 days, 23:59:30` rather than `-1 day, 0:00:30`.
    let days = total.div_euclid(US_PER_DAY);
    let rem = total.rem_euclid(US_PER_DAY);
    let secs = rem / US_PER_SEC;
    let us = rem % US_PER_SEC;
    let clock = if us != 0 {
        format!(
            "{}:{:02}:{:02}.{:06}",
            secs / 3600,
            (secs % 3600) / 60,
            secs % 60,
            us
        )
    } else {
        format!("{}:{:02}:{:02}", secs / 3600, (secs % 3600) / 60, secs % 60)
    };
    if days == 0 {
        clock
    } else if days.abs() == 1 {
        format!("{} day, {}", days, clock)
    } else {
        format!("{} days, {}", days, clock)
    }
}

/// `timedelta.__repr__`: named arguments, omitting the ones that are zero.
fn timedelta_repr(total: i64) -> String {
    if total == 0 {
        return "datetime.timedelta(0)".to_string();
    }
    let days = total.div_euclid(US_PER_DAY);
    let secs = (total.div_euclid(US_PER_SEC)).rem_euclid(SECS_PER_DAY);
    let us = total.rem_euclid(US_PER_SEC);
    let mut parts = Vec::new();
    if days != 0 {
        parts.push(format!("days={}", days));
    }
    if secs != 0 {
        parts.push(format!("seconds={}", secs));
    }
    if us != 0 {
        parts.push(format!("microseconds={}", us));
    }
    format!("datetime.timedelta({})", parts.join(", "))
}

// ---------------------------------------------------------------------------
// module namespace
// ---------------------------------------------------------------------------

/// `date.today()`, `datetime.now()` and `datetime.fromisoformat` need the wall
/// clock and the calendar, so they are module-level callables.
pub fn module_call(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let r = match name {
        "__dt_today" => {
            let (y, mo, d, _) = now_fields();
            let class = match date_class(interp) {
                Ok(c) => c,
                Err(e) => return Some(Err(e)),
            };
            Ok(new_instance(
                class,
                vec![
                    ("_y", Value::Int(y)),
                    ("_mo", Value::Int(mo)),
                    ("_d", Value::Int(d)),
                ],
            ))
        }
        // A `struct_time` prints its fields by name, unlike the tuple it
        // otherwise behaves like.
        "__st_repr" => {
            let Some(Value::Tuple(items)) = args.first() else {
                return Some(Err(NyxError::type_error("struct_time needs its values")));
            };
            let mut parts = Vec::new();
            for (name, v) in STRUCT_TIME_FIELDS.iter().zip(items.iter()) {
                parts.push(format!("{}={}", name, v.repr()));
            }
            Ok(Value::str(&format!(
                "time.struct_time({})",
                parts.join(", ")
            )))
        }
        "__st_getitem" => {
            let Some(Value::Instance(inst)) = args.first() else {
                return Some(Err(NyxError::type_error("struct_time needs an instance")));
            };
            let Some(Value::Tuple(values)) = inst.borrow().attrs.borrow().get_str("_values") else {
                return Some(Err(NyxError::type_error("struct_time has no values")));
            };
            let index = match args.get(1) {
                Some(Value::Int(i)) => *i,
                Some(Value::Slice(a, b, _)) => {
                    let len = values.len() as i64;
                    let start = a.unwrap_or(0);
                    let start = if start < 0 { start + len } else { start };
                    let end = b.unwrap_or(len);
                    let end = if end < 0 { end + len } else { end };
                    let start = start.clamp(0, len) as usize;
                    let end = end.clamp(0, len) as usize;
                    return Some(Ok(Value::tuple(
                        values[start.min(end)..end.max(start)].to_vec(),
                    )));
                }
                _ => {
                    return Some(Err(NyxError::type_error(
                        "struct_time index must be an integer",
                    )))
                }
            };
            let len = values.len() as i64;
            let index = if index < 0 { index + len } else { index };
            if index < 0 || index >= len {
                return Some(Err(NyxError::index_error("tuple index out of range")));
            }
            Ok(values[index as usize].clone())
        }
        "__st_len" => {
            let Some(Value::Instance(inst)) = args.first() else {
                return Some(Err(NyxError::type_error("struct_time needs an instance")));
            };
            let n = match inst.borrow().attrs.borrow().get_str("_values") {
                Some(Value::Tuple(values)) => values.len() as i64,
                _ => 0,
            };
            Ok(Value::Int(n))
        }
        "__st_eq" => {
            let (Some(Value::Instance(a)), Some(other)) = (args.first(), args.get(1)) else {
                return Some(Ok(Value::Bool(false)));
            };
            let left = a.borrow().attrs.borrow().get_str("_values");
            let right = match other {
                Value::Instance(b) => b.borrow().attrs.borrow().get_str("_values"),
                Value::Tuple(t) => Some(Value::Tuple(t.clone())),
                _ => None,
            };
            Ok(Value::Bool(match (left, right) {
                (Some(x), Some(y)) => x.eq_value(&y),
                _ => false,
            }))
        }
        // `__repr__` and `__str__` share the offset formatting: the repr names
        // the class, while `str` is just the zone name.
        "__dt_tz_repr" => {
            let as_repr = args.get(1).map(|v| v.is_truthy()).unwrap_or(false);
            let (offset, name) = tz_fields(args.first());
            let label = tz_label(offset, name.as_deref());
            if !as_repr {
                Ok(Value::str(&label))
            } else if offset == 0 && name.is_none() {
                // The zero-offset singleton has its own repr form.
                Ok(Value::str("datetime.timezone.utc"))
            } else {
                let inner = timedelta_repr(offset * US_PER_SEC);
                Ok(Value::str(&match name {
                    Some(n) => format!("datetime.timezone({}, '{}')", inner, n),
                    None => format!("datetime.timezone({})", inner),
                }))
            }
        }
        "__dt_tz_utcoffset" => {
            let (offset, _) = tz_fields(args.first());
            let class = match timedelta_class(interp) {
                Ok(c) => c,
                Err(e) => return Some(Err(e)),
            };
            Ok(new_instance(
                class,
                vec![("_tdus", Value::Int(offset * US_PER_SEC))],
            ))
        }
        // Two zones are equal when their offsets are, whatever they are called.
        "__dt_tz_eq" => {
            let (a, _) = tz_fields(args.first());
            let same_class = match (args.first(), args.get(1)) {
                (Some(Value::Instance(x)), Some(Value::Instance(y))) => {
                    x.borrow().class.name == y.borrow().class.name
                }
                _ => false,
            };
            if !same_class {
                Ok(Value::Bool(false))
            } else {
                let (b, _) = tz_fields(args.get(1));
                Ok(Value::Bool(a == b))
            }
        }
        "__dt_tz_hash" => {
            let (offset, _) = tz_fields(args.first());
            Ok(Value::Int(offset))
        }
        "__dt_tz_tzname" => {
            let (offset, name) = tz_fields(args.first());
            Ok(Value::str(&tz_label(offset, name.as_deref())))
        }
        // `timezone(timedelta, name=None)` normalises the offset to whole
        // minutes and refuses anything a whole-day zone cannot hold.
        "__dt_tz_init" | "__dt_timezone_init" => {
            let Some(Value::Instance(inst)) = args.first() else {
                return Some(Err(NyxError::type_error(
                    "timezone() needs an instance".to_string(),
                )));
            };
            let Some(Value::Instance(td)) = args.get(1) else {
                return Some(Err(NyxError::type_error(format!(
                    "timezone() argument 1 must be datetime.timedelta, not {}",
                    match args.get(1) {
                        Some(v) => v.type_name().into_owned(),
                        None => "nothing".to_string(),
                    }
                ))));
            };
            let total = match td.borrow().attrs.borrow().get_str("_tdus") {
                Some(Value::Int(n)) => n,
                _ => 0,
            };
            // `timedelta` stores microseconds; the zone offset is whole minutes.
            let secs = total.div_euclid(US_PER_SEC);
            if total.rem_euclid(US_PER_SEC) != 0 || secs.rem_euclid(60) != 0 {
                return Some(Err(NyxError::value_error(
                    "offset must be a timedelta representing a whole number of minutes".to_string(),
                )));
            }
            if secs <= -SECS_PER_DAY || secs >= SECS_PER_DAY {
                return Some(Err(NyxError::value_error(format!(
                    "offset must be a timedelta strictly between -timedelta(hours=24) and timedelta(hours=24), not {}",
                    timedelta_repr(total)
                ))));
            }
            // A third argument names the zone, and CPython accepts a string
            // only: passing `None` explicitly is an error rather than "no
            // name", which is what leaving the argument out means.
            let name = match args.get(2) {
                Some(Value::Str(s)) => Value::str(s),
                // The generated default stands for "no third argument".
                Some(Value::Builtin(b)) if b.name == "dataclasses.MISSING" => Value::None,
                Some(other) => {
                    return Some(Err(NyxError::type_error(format!(
                        "timezone() argument 2 must be str, not {}",
                        type_label(other)
                    ))))
                }
                None => Value::None,
            };
            let mut b = inst.borrow_mut();
            b.attrs.borrow_mut().insert_str("_offset", Value::Int(secs));
            b.attrs.borrow_mut().insert_str("_name", name);
            Ok(Value::None)
        }
        "__dt_fromtimestamp" => {
            // The seconds count from the epoch; a `tz` argument only shifts the
            // offset the result records, since the fields are already UTC.
            let Some(Value::Float(secs)) = args.first().cloned() else {
                let Some(Value::Int(secs)) = args.first().cloned() else {
                    return Some(Err(NyxError::type_error(
                        "fromtimestamp() argument must be a number",
                    )));
                };
                return Some(from_epoch(interp, secs, args.get(1)));
            };
            from_epoch(interp, secs as i64, args.get(1))
        }
        "__dt_now" => {
            let (y, mo, d, us_of_day) = now_fields();
            let class = match datetime_class(interp) {
                Ok(c) => c,
                Err(e) => return Some(Err(e)),
            };
            let secs = us_of_day / US_PER_SEC;
            let us = us_of_day % US_PER_SEC;
            let built = new_instance(
                class,
                vec![
                    ("_y", Value::Int(y)),
                    ("_mo", Value::Int(mo)),
                    ("_d", Value::Int(d)),
                    ("_hh", Value::Int(secs / 3600)),
                    ("_mi", Value::Int((secs % 3600) / 60)),
                    ("_ss", Value::Int(secs % 60)),
                    ("_us", Value::Int(us)),
                ],
            );
            // `now(tz)` reports the current instant in the zone it was given;
            // since the runtime's clock is already UTC, only the record of the
            // offset has to be attached. Reached through the class it is a
            // plain built-in with the zone first, and through an instance the
            // receiver comes first, so the zone is the last argument either way.
            if let Some(tz) = args.last() {
                if let Value::Instance(inst) = &built {
                    if let Err(e) = attach_tz(inst, Some(tz.clone())) {
                        return Some(Err(e));
                    }
                }
            }
            Ok(built)
        }
        "__dt_fromordinal" => {
            let n = as_int(interp, args.first());
            let (y, mo, d) = civil_from_days(n - 719_163);
            let class = match date_class(interp) {
                Ok(c) => c,
                Err(e) => return Some(Err(e)),
            };
            Ok(new_instance(
                class,
                vec![
                    ("_y", Value::Int(y)),
                    ("_mo", Value::Int(mo)),
                    ("_d", Value::Int(d)),
                ],
            ))
        }
        "__dt_date_fromisoformat" | "__dt_datetime_fromisoformat" => {
            let Some(Value::Str(s)) = args.first() else {
                return Some(Err(NyxError::type_error(
                    "fromisoformat() argument must be str",
                )));
            };
            let is_dt = name.contains("datetime");
            match parse_iso(s, is_dt) {
                Some(parsed) => {
                    if is_dt {
                        let class = match datetime_class(interp) {
                            Ok(c) => c,
                            Err(e) => return Some(Err(e)),
                        };
                        Ok(new_instance(
                            class,
                            vec![
                                ("_y", Value::Int(parsed.0)),
                                ("_mo", Value::Int(parsed.1)),
                                ("_d", Value::Int(parsed.2)),
                                ("_hh", Value::Int(parsed.3)),
                                ("_mi", Value::Int(parsed.4)),
                                ("_ss", Value::Int(parsed.5)),
                                ("_us", Value::Int(parsed.6)),
                            ],
                        ))
                    } else {
                        let class = match date_class(interp) {
                            Ok(c) => c,
                            Err(e) => return Some(Err(e)),
                        };
                        Ok(new_instance(
                            class,
                            vec![
                                ("_y", Value::Int(parsed.0)),
                                ("_mo", Value::Int(parsed.1)),
                                ("_d", Value::Int(parsed.2)),
                            ],
                        ))
                    }
                }
                None => Err(NyxError::value_error(format!(
                    "Invalid isoformat string: '{}'",
                    s
                ))),
            }
        }
        "__dt_strptime" => {
            let (Some(Value::Str(text)), Some(Value::Str(fmt))) = (args.first(), args.get(1))
            else {
                return Some(Err(NyxError::type_error(
                    "strptime() takes a string and a format string",
                )));
            };
            match parse_strptime(text, fmt) {
                Some(parsed) => {
                    let class = match datetime_class(interp) {
                        Ok(c) => c,
                        Err(e) => return Some(Err(e)),
                    };
                    Ok(new_instance(
                        class,
                        vec![
                            ("_y", Value::Int(parsed.0)),
                            ("_mo", Value::Int(parsed.1)),
                            ("_d", Value::Int(parsed.2)),
                            ("_hh", Value::Int(parsed.3)),
                            ("_mi", Value::Int(parsed.4)),
                            ("_ss", Value::Int(parsed.5)),
                            ("_us", Value::Int(parsed.6)),
                        ],
                    ))
                }
                None => Err(NyxError::value_error(format!(
                    "time data '{}' does not match format '{}'",
                    text, fmt
                ))),
            }
        }
        "__dt_combine" => {
            // `datetime.combine(date, time)` takes the calendar fields from the
            // date and the clock fields from the time.
            let (Some(date), Some(time)) = (args.first(), args.get(1)) else {
                return Some(Err(NyxError::type_error(
                    "combine() takes a date and a time",
                )));
            };
            let read = |v: Option<&Value>, name: &str| -> Option<i64> {
                match v {
                    Some(Value::Instance(inst)) => match inst.borrow().attrs.borrow().get_name(&name) {
                        Some(Value::Int(n)) => Some(n),
                        _ => None,
                    },
                    _ => None,
                }
            };
            let Some(y) = read(Some(date), "_y") else {
                return Some(Err(NyxError::type_error("combine() expected a date")));
            };
            let (mo, d) = (read(Some(date), "_mo"), read(Some(date), "_d"));
            let (Some(mo), Some(d)) = (mo, d) else {
                return Some(Err(NyxError::type_error("combine() expected a date")));
            };
            let clock = match time {
                Value::Instance(inst) => inst.borrow().attrs.clone(),
                _ => return Some(Err(NyxError::type_error("combine() expected a time"))),
            };
            let read_t = |name: &str| match clock.borrow().get_str(name) {
                Some(Value::Int(n)) => n,
                _ => 0,
            };
            let class = match datetime_class(interp) {
                Ok(c) => c,
                Err(e) => return Some(Err(e)),
            };
            Ok(new_instance(
                class,
                vec![
                    ("_y", Value::Int(y)),
                    ("_mo", Value::Int(mo)),
                    ("_d", Value::Int(d)),
                    ("_hh", Value::Int(read_t("_hh"))),
                    ("_mi", Value::Int(read_t("_mi"))),
                    ("_ss", Value::Int(read_t("_ss"))),
                    ("_us", Value::Int(read_t("_us"))),
                ],
            ))
        }
        _ => return None,
    };
    let _ = kwargs;
    Some(r)
}

/// `(year, month, day, microseconds-since-midnight)` for the local clock.
fn now_fields() -> (i64, i64, i64, i64) {
    use std::time::{SystemTime, UNIX_EPOCH};
    let since = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_us = since.as_micros() as i64;
    let day = total_us.div_euclid(US_PER_DAY);
    let rem = total_us.rem_euclid(US_PER_DAY);
    let (y, mo, d) = civil_from_days(day);
    (y, mo, d, rem)
}

/// `YYYY-MM-DD[( |T)HH:MM[:SS[.ffffff]]]`.
/// Read `text` against a `%`-format, returning the same tuple `parse_iso` does.
///
/// The directives `strftime` can write are the ones this reads, so a value can
/// round-trip through a format. A directive that is not recognised, or a field
/// that does not parse, makes the whole match fail; the caller turns that into
/// the `ValueError` CPython raises.
/// The epoch seconds a set of calendar fields denotes.
pub fn epoch_from_fields(y: i64, mo: i64, d: i64, hh: i64, mi: i64, ss: i64) -> i64 {
    days_from_civil(y, mo, d) * SECS_PER_DAY + hh * 3600 + mi * 60 + ss
}

/// `time.asctime`: the fixed-width form of a nine-field record.
pub fn time_asctime(stamp: &[Value]) -> String {
    let field = |i: usize| -> i64 {
        match stamp.get(i) {
            Some(Value::Int(n)) => *n,
            _ => 0,
        }
    };
    const NAMES: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let wday = field(6).clamp(0, 6) as usize;
    let mo = (field(1) - 1).clamp(0, 11) as usize;
    format!(
        "{} {} {:2} {:02}:{:02}:{:02} {}",
        NAMES[wday],
        MONTHS[mo],
        field(2),
        field(3),
        field(4),
        field(5),
        field(0)
    )
}

pub fn parse_strptime(text: &str, fmt: &str) -> Option<(i64, i64, i64, i64, i64, i64, i64)> {
    let mut y = 1900;
    let mut mo = 1;
    let mut d = 1;
    let mut hh = 0;
    let mut mi = 0;
    let mut ss = 0;
    let mut us = 0;
    let chars: Vec<char> = text.chars().collect();
    let mut pos = 0usize;
    let mut fmt_chars = fmt.chars();
    // One or two digits, which is what `%m`/`%d`/`%H` accept: CPython reads a
    // single digit when the field is written that way, so "Mar 5 2024" parses.
    let digits = |pos: &mut usize, n: usize| -> Option<i64> {
        let start = *pos;
        while *pos < chars.len() && chars[*pos].is_ascii_digit() && *pos - start < n {
            *pos += 1;
        }
        if *pos == start {
            return None;
        }
        chars[start..*pos].iter().collect::<String>().parse().ok()
    };
    // Read a variable-width run of digits, for `%Y`/`%j`-style fields.
    let run = |pos: &mut usize| -> Option<i64> {
        let start = *pos;
        while *pos < chars.len() && chars[*pos].is_ascii_digit() {
            *pos += 1;
        }
        if *pos == start {
            return None;
        }
        chars[start..*pos].iter().collect::<String>().parse().ok()
    };
    while let Some(c) = fmt_chars.next() {
        if c != '%' {
            if c == ' ' {
                // A space in the format matches any run of spaces, as in CPython.
                while pos < chars.len() && chars[pos].is_whitespace() {
                    pos += 1;
                }
                continue;
            }
            if pos >= chars.len() || chars[pos] != c {
                return None;
            }
            pos += 1;
            continue;
        }
        let spec = fmt_chars.next()?;
        match spec {
            'Y' => y = run(&mut pos)?,
            'y' => {
                let v = digits(&mut pos, 2)?;
                y = if v < 69 { 2000 + v } else { 1900 + v };
            }
            'm' => mo = digits(&mut pos, 2)?,
            'd' => d = digits(&mut pos, 2)?,
            'H' => hh = digits(&mut pos, 2)?,
            'M' => mi = digits(&mut pos, 2)?,
            'S' => ss = digits(&mut pos, 2)?,
            'f' => {
                // Up to six fractional digits, left-aligned into microseconds.
                let start = pos;
                while pos < chars.len() && chars[pos].is_ascii_digit() && pos - start < 6 {
                    pos += 1;
                }
                if pos == start {
                    return None;
                }
                let frac: String = chars[start..pos].iter().collect();
                let padded = format!("{:0<6}", frac);
                us = padded[..6].parse::<i64>().ok()?;
            }
            'b' | 'B' => {
                const MONTHS: [&str; 12] = [
                    "january",
                    "february",
                    "march",
                    "april",
                    "may",
                    "june",
                    "july",
                    "august",
                    "september",
                    "october",
                    "november",
                    "december",
                ];
                let lower: String = chars[pos..].iter().collect::<String>().to_lowercase();
                // `%b` accepts the three-letter abbreviation and `%B` the full
                // name; CPython also lets `%b` accept the full name and `%B` the
                // abbreviation, so both are tried for either directive.
                let mut found: Option<(i64, usize)> = None;
                for (i, name) in MONTHS.iter().enumerate() {
                    for candidate in [&name[..3], *name] {
                        if lower.starts_with(candidate) {
                            let take = candidate.chars().count();
                            // Prefer the longest match so "march" is not read as
                            // "mar" followed by unparsed text.
                            if found.map(|(_, len)| take > len).unwrap_or(true) {
                                found = Some((i as i64 + 1, take));
                            }
                        }
                    }
                }
                let (value, take) = found?;
                mo = value;
                pos += take;
            }
            '%' => {
                if pos >= chars.len() || chars[pos] != '%' {
                    return None;
                }
                pos += 1;
            }
            _ => return None,
        }
    }
    if pos != chars.len() {
        return None;
    }
    check_date(y, mo, d).ok()?;
    if !(0..24).contains(&hh) || !(0..60).contains(&mi) || !(0..60).contains(&ss) {
        return None;
    }
    Some((y, mo, d, hh, mi, ss, us))
}

fn parse_iso(s: &str, want_time: bool) -> Option<(i64, i64, i64, i64, i64, i64, i64)> {
    let (date_part, time_part) = match s.find(['T', ' ']) {
        Some(i) => (&s[..i], Some(&s[i + 1..])),
        None => (s, None),
    };
    let mut dp = date_part.split('-');
    let y = dp.next()?.parse::<i64>().ok()?;
    let mo = dp.next()?.parse::<i64>().ok()?;
    let d = dp.next()?.parse::<i64>().ok()?;
    let mut hh = 0;
    let mut mi = 0;
    let mut ss = 0;
    let mut us = 0;
    if let Some(t) = time_part {
        let (clock, _offset) = match t.find(['+']) {
            Some(i) => (&t[..i], Some(&t[i..])),
            None => (t, None),
        };
        let mut tp = clock.split(':');
        hh = tp.next().unwrap_or("0").parse::<i64>().ok()?;
        mi = tp.next().unwrap_or("0").parse::<i64>().ok()?;
        if let Some(sec) = tp.next() {
            match sec.split_once('.') {
                Some((whole, frac)) => {
                    ss = whole.parse::<i64>().ok()?;
                    let padded = format!("{:0<6}", frac);
                    us = padded[..6].parse::<i64>().ok()?;
                }
                None => ss = sec.parse::<i64>().ok()?,
            }
        }
    } else if want_time {
        return None;
    }
    check_date(y, mo, d).ok()?;
    Some((y, mo, d, hh, mi, ss, us))
}

pub fn module(interp: &mut Interp) -> Result<Value, NyxError> {
    let mut d = Dict::new();
    d.insert(Value::str("__nyx_module__"), Value::Bool(true));
    d.insert(Value::str("__name__"), Value::str("datetime"));
    let date = date_class(interp)?;
    let datetime = datetime_class(interp)?;
    let time = time_class(interp)?;
    let timedelta = timedelta_class(interp)?;

    let mut date_attrs = Vec::new();
    date_attrs.push(("today", builtin("__dt_today")));
    date_attrs.push(("fromordinal", builtin("__dt_fromordinal")));
    date_attrs.push(("fromisoformat", builtin("__dt_date_fromisoformat")));
    d.insert(Value::str("date"), with_methods(&date, date_attrs));

    let mut dt_attrs = Vec::new();
    dt_attrs.push(("now", builtin("__dt_now")));
    dt_attrs.push(("utcnow", builtin("__dt_now")));
    dt_attrs.push(("fromtimestamp", builtin("__dt_fromtimestamp")));
    dt_attrs.push(("fromisoformat", builtin("__dt_datetime_fromisoformat")));
    dt_attrs.push(("strptime", builtin("__dt_strptime")));
    dt_attrs.push(("combine", builtin("__dt_combine")));
    d.insert(Value::str("datetime"), with_methods(&datetime, dt_attrs));
    // `datetime.timezone` is a namespace whose `utc` member is the zero-offset
    // singleton; a timezone instance records its offset in `_offset` seconds,
    // which is what `fromtimestamp` reads.
    let timezone = timezone_class(interp)?;
    d.insert(Value::str("timezone"), Value::Class(timezone));
    d.insert(Value::str("time"), Value::Class(time));
    d.insert(Value::str("timedelta"), Value::Class(timedelta));
    d.insert(Value::str("MINYEAR"), Value::Int(1));
    d.insert(Value::str("MAXYEAR"), Value::Int(9999));
    d.insert(Value::str("date_"), Value::Class(date_class(interp)?));
    Ok(Value::Dict(Rc::new(RefCell::new(d))))
}

/// A class object with extra callables attached, so `date.today()` resolves as
/// an attribute of the class rather than an instance method.
fn with_methods(class: &Rc<Class>, extra: Vec<(&str, Value)>) -> Value {
    let mut attrs = class.attrs.borrow().clone();
    for (name, value) in extra {
        attrs.insert(name.to_string(), value);
    }
    Value::Class(Rc::new(Class {
        name: class.name.clone(),
        qualname: class.qualname.clone(),
        module: RefCell::new(String::new()),
        type_params: class.type_params.clone(),
        bases: class.bases.clone(),
        attrs: RefCell::new(attrs),
        attr_order: RefCell::new(class.attr_order.borrow().clone()),
        slots: RefCell::new(class.slots.borrow().clone()),
        has_dict: RefCell::new(*class.has_dict.borrow()),
        metaclass: RefCell::new(class.metaclass.borrow().clone()),
    }))
}
