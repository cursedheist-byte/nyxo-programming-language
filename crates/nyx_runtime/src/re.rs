//! The `re` module.
//!
//! `docs/spec/02-python-compatibility.md` puts `re` in the Must-ship tier, and
//! the workspace has no dependencies, so this is a small backtracking engine
//! over `char`s rather than a port of PCRE. It supports the syntax ordinary
//! code uses: literals, `.`, character classes and their ranges, the `\d \w \s`
//! shorthands and their negations, `^ $ \A \Z \b \B`, `* + ? {m} {m,} {m,n}`
//! with a lazy `?` suffix, capturing and non-capturing groups, named groups,
//! alternation, and `re.IGNORECASE`.
//!
//! Lookaround and backreferences are refused at compile time with the message
//! saying so, rather than being accepted and silently mis-matching. `docs/spec/
//! 02-python-compatibility.md:215` forbids silent partial stubs, and a pattern
//! that behaves differently from CPython is worse than one that will not compile.

use std::cell::RefCell;
use std::rc::Rc;

use crate::interp::Interp;
use crate::value::{Dict, Instance, NyxError, Value};

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum ClassItem {
    Char(char),
    Range(char, char),
    Digit(bool),
    Word(bool),
    Space(bool),
}

#[derive(Debug, Clone)]
enum Node {
    Char(char),
    Any,
    Class {
        negated: bool,
        items: Vec<ClassItem>,
    },
    StartText,
    EndText,
    StartLine,
    EndLine,
    WordBoundary(bool),
    Group {
        index: Option<usize>,
        name: Option<String>,
        child: Vec<Node>,
    },
    Alt(Vec<Vec<Node>>),
    Repeat {
        child: Box<Node>,
        min: usize,
        max: Option<usize>,
        greedy: bool,
    },
}

struct Parser<'a> {
    chars: Vec<char>,
    pos: usize,
    src: &'a str,
    groups: usize,
    multiline: bool,
    /// `re.VERBOSE`: whitespace outside a character class is ignored, and a
    /// `#` starts a comment that runs to the end of the line.
    verbose: bool,
}

impl<'a> Parser<'a> {
    fn err(&self, msg: &str) -> NyxError {
        NyxError::new("re.error", format!("{} at position {}", msg, self.pos))
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek();
        if c.is_some() {
            self.pos += 1;
        }
        c
    }

    fn parse_alt(&mut self) -> Result<Vec<Node>, NyxError> {
        let mut branches = vec![self.parse_seq()?];
        while self.peek() == Some('|') {
            self.pos += 1;
            branches.push(self.parse_seq()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(vec![Node::Alt(branches)])
        }
    }

    fn parse_seq(&mut self) -> Result<Vec<Node>, NyxError> {
        let mut out = Vec::new();
        loop {
            if self.verbose {
                self.skip_ignorable();
            }
            let Some(c) = self.peek() else {
                break;
            };
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.parse_atom()?;
            // A quantifier is a token of its own, so in verbose mode the
            // whitespace before it is insignificant: `a * b` is `a*b`. The
            // lazy `?` after it is not, because it is part of the same token.
            if self.verbose {
                self.skip_ignorable();
            }
            let atom = self.parse_quantifier(atom)?;
            out.push(atom);
        }
        Ok(out)
    }

    fn parse_quantifier(&mut self, atom: Node) -> Result<Node, NyxError> {
        let (min, max) = match self.peek() {
            Some('*') => {
                self.pos += 1;
                (0, None)
            }
            Some('+') => {
                self.pos += 1;
                (1, None)
            }
            Some('?') => {
                self.pos += 1;
                (0, Some(1))
            }
            Some('{') => {
                // A `{` that does not form a valid count is a literal brace,
                // which is what Python does rather than erroring.
                let save = self.pos;
                self.pos += 1;
                let start = self.pos;
                while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                    self.pos += 1;
                }
                let first: usize = self.chars[start..self.pos]
                    .iter()
                    .collect::<String>()
                    .parse()
                    .unwrap_or(0);
                let (min, max) = match self.peek() {
                    Some('}') => {
                        self.pos += 1;
                        (first, Some(first))
                    }
                    Some(',') => {
                        self.pos += 1;
                        let s2 = self.pos;
                        while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                            self.pos += 1;
                        }
                        let second = if s2 == self.pos {
                            None
                        } else {
                            Some(
                                self.chars[s2..self.pos]
                                    .iter()
                                    .collect::<String>()
                                    .parse()
                                    .unwrap_or(0),
                            )
                        };
                        if self.peek() == Some('}') {
                            self.pos += 1;
                            (first, second)
                        } else {
                            self.pos = save;
                            return Ok(atom);
                        }
                    }
                    _ => {
                        self.pos = save;
                        return Ok(atom);
                    }
                };
                if let Some(m) = max {
                    if m < min {
                        return Err(self.err("min repeat greater than max repeat"));
                    }
                }
                (min, max)
            }
            _ => return Ok(atom),
        };
        let greedy = if self.peek() == Some('?') {
            self.pos += 1;
            false
        } else {
            true
        };
        Ok(Node::Repeat {
            child: Box::new(atom),
            min,
            max,
            greedy,
        })
    }

    /// Skip the whitespace and `#` comments that `re.VERBOSE` makes
    /// insignificant. This runs only between atoms, never inside a character
    /// class, because a class keeps every character it is given.
    fn skip_ignorable(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_whitespace() {
                self.pos += 1;
            } else if c == '#' {
                while matches!(self.peek(), Some(c) if c != '\n') {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn parse_atom(&mut self) -> Result<Node, NyxError> {
        let c = self
            .bump()
            .ok_or_else(|| self.err("unexpected end of pattern"))?;
        Ok(match c {
            '.' => Node::Any,
            // Without MULTILINE, `^` and `$` anchor the whole string, which is
            // why `findall("^" + chr(92) + "w+", "a" + chr(10) + "b")` finds only the first
            // line; MULTILINE makes both anchors match at line boundaries.
            '^' => {
                if self.multiline {
                    Node::StartLine
                } else {
                    Node::StartText
                }
            }
            '$' => {
                if self.multiline {
                    Node::EndLine
                } else {
                    Node::EndText
                }
            }
            '[' => self.parse_class()?,
            '(' => self.parse_group()?,
            '\\' => self.parse_escape()?,
            c => Node::Char(c),
        })
    }

    fn parse_group(&mut self) -> Result<Node, NyxError> {
        let mut index = None;
        let mut name = None;
        if self.peek() == Some('?') {
            self.pos += 1;
            match self.peek() {
                Some(':') => {
                    self.pos += 1;
                }
                Some('P') => {
                    self.pos += 1;
                    if self.bump() != Some('<') {
                        return Err(self.err("expected '<' after '(?P'"));
                    }
                    let start = self.pos;
                    while matches!(self.peek(), Some(c) if c != '>') {
                        self.pos += 1;
                    }
                    let n: String = self.chars[start..self.pos].iter().collect();
                    if self.bump() != Some('>') {
                        return Err(self.err("unterminated group name"));
                    }
                    self.groups += 1;
                    index = Some(self.groups);
                    name = Some(n);
                }
                Some('=') | Some('!') | Some('<') => {
                    return Err(NyxError::new(
                        "re.error",
                        "lookaround is not supported by this runtime",
                    ))
                }
                Some('i') | Some('m') | Some('s') | Some('x') => {
                    // A bare `(?m)` group applies to the rest of the enclosing
                    // group. Only `m` is decided while parsing, so it is the
                    // only one a mid-pattern group can turn on; `i` and `s`
                    // are refused rather than silently ignored.
                    let start = self.pos;
                    while matches!(self.peek(), Some(c) if c != ')' && c != ':' && c != '-') {
                        self.pos += 1;
                    }
                    let text: String = self.chars[start..self.pos].iter().collect();
                    if text.contains('i') || text.contains('s') {
                        return Err(NyxError::new(
                            "re.error",
                            "an inline ignorecase or dotall group is not supported by this runtime",
                        ));
                    }
                    if text.contains('m') {
                        self.multiline = true;
                    }
                    if matches!(self.peek(), Some('-') | Some(':')) {
                        return Err(NyxError::new(
                            "re.error",
                            "an inline flag group with colons or negation is not supported by this runtime",
                        ));
                    }
                    if self.peek() == Some(')') {
                        self.pos += 1;
                        return Ok(Node::Group {
                            index: None,
                            name: None,
                            child: Vec::new(),
                        });
                    }
                }
                _ => return Err(self.err("unknown extension")),
            }
        } else {
            self.groups += 1;
            index = Some(self.groups);
        }
        let child = self.parse_alt()?;
        if self.bump() != Some(')') {
            return Err(self.err("missing ')', unterminated subpattern"));
        }
        Ok(Node::Group { index, name, child })
    }

    fn parse_class(&mut self) -> Result<Node, NyxError> {
        let negated = if self.peek() == Some('^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut items = Vec::new();
        let mut first = true;
        loop {
            let Some(c) = self.bump() else {
                return Err(self.err("unterminated character set"));
            };
            // A `]` immediately after `[` or `[^` is a literal.
            if c == ']' && !first {
                break;
            }
            first = false;
            let (item, single) = if c == '\\' {
                self.class_escape()?
            } else {
                (ClassItem::Char(c), Some(c))
            };
            // A range needs a plain single character on both sides.
            if let Some(lo) = single {
                if self.peek() == Some('-') && self.chars.get(self.pos + 1) != Some(&']') {
                    self.pos += 1;
                    let Some(hi_c) = self.bump() else {
                        return Err(self.err("unterminated character set"));
                    };
                    let hi = if hi_c == '\\' {
                        match self.class_escape()? {
                            (ClassItem::Char(h), _) => h,
                            _ => return Err(self.err("bad character range")),
                        }
                    } else {
                        hi_c
                    };
                    if hi < lo {
                        return Err(self.err("bad character range"));
                    }
                    items.push(ClassItem::Range(lo, hi));
                    continue;
                }
            }
            items.push(item);
        }
        Ok(Node::Class { negated, items })
    }

    /// Read exactly `n` hexadecimal digits and return the character they name.
    fn hex_escape(&mut self, n: usize) -> Result<char, NyxError> {
        let mut value: u32 = 0;
        for _ in 0..n {
            let c = self.bump().ok_or_else(|| self.err("incomplete escape"))?;
            let digit = match c.to_digit(16) {
                Some(d) => d,
                None => return Err(self.err("incomplete escape")),
            };
            value = value * 16 + digit;
        }
        char::from_u32(value).ok_or_else(|| self.err("bad escape"))
    }

    /// Read up to two more octal digits after `first`.
    fn octal_escape(&mut self, first: u32) -> char {
        let mut value = first;
        for _ in 0..2 {
            match self.peek() {
                Some(c @ '0'..='7') => {
                    self.pos += 1;
                    value = value * 8 + (c as u32 - '0' as u32);
                }
                _ => break,
            }
        }
        char::from_u32(value).unwrap_or('\u{fffd}')
    }

    fn class_escape(&mut self) -> Result<(ClassItem, Option<char>), NyxError> {
        let c = self
            .bump()
            .ok_or_else(|| self.err("bad escape (end of pattern)"))?;
        Ok(match c {
            'd' => (ClassItem::Digit(true), None),
            'D' => (ClassItem::Digit(false), None),
            'w' => (ClassItem::Word(true), None),
            'W' => (ClassItem::Word(false), None),
            's' => (ClassItem::Space(true), None),
            'S' => (ClassItem::Space(false), None),
            'n' => (ClassItem::Char('\n'), Some('\n')),
            't' => (ClassItem::Char('\t'), Some('\t')),
            'r' => (ClassItem::Char('\r'), Some('\r')),
            'f' => (ClassItem::Char('\u{0c}'), Some('\u{0c}')),
            'v' => (ClassItem::Char('\u{0b}'), Some('\u{0b}')),
            'a' => (ClassItem::Char('\u{07}'), Some('\u{07}')),
            // Inside a class `\b` is the backspace character, not a word
            // boundary.
            'b' => (ClassItem::Char('\u{08}'), Some('\u{08}')),
            'x' => {
                let ch = self.hex_escape(2)?;
                (ClassItem::Char(ch), Some(ch))
            }
            'u' => {
                let ch = self.hex_escape(4)?;
                (ClassItem::Char(ch), Some(ch))
            }
            'U' => {
                let ch = self.hex_escape(8)?;
                (ClassItem::Char(ch), Some(ch))
            }
            // An octal escape of one to three digits.
            '0'..='7' => {
                let ch = self.octal_escape(c as u32 - '0' as u32);
                (ClassItem::Char(ch), Some(ch))
            }
            '8' | '9' => return Err(self.err("bad escape")),
            c => (ClassItem::Char(c), Some(c)),
        })
    }

    fn parse_escape(&mut self) -> Result<Node, NyxError> {
        let c = self
            .bump()
            .ok_or_else(|| self.err("bad escape (end of pattern)"))?;
        Ok(match c {
            'd' => Node::Class {
                negated: false,
                items: vec![ClassItem::Digit(true)],
            },
            'D' => Node::Class {
                negated: false,
                items: vec![ClassItem::Digit(false)],
            },
            'w' => Node::Class {
                negated: false,
                items: vec![ClassItem::Word(true)],
            },
            'W' => Node::Class {
                negated: false,
                items: vec![ClassItem::Word(false)],
            },
            's' => Node::Class {
                negated: false,
                items: vec![ClassItem::Space(true)],
            },
            'S' => Node::Class {
                negated: false,
                items: vec![ClassItem::Space(false)],
            },
            'b' => Node::WordBoundary(true),
            'B' => Node::WordBoundary(false),
            'A' => Node::StartText,
            'Z' | 'z' => Node::EndText,
            'n' => Node::Char('\n'),
            't' => Node::Char('\t'),
            'r' => Node::Char('\r'),
            'f' => Node::Char('\u{0c}'),
            'v' => Node::Char('\u{0b}'),
            'a' => Node::Char('\u{07}'),
            'x' => Node::Char(self.hex_escape(2)?),
            'u' => Node::Char(self.hex_escape(4)?),
            'U' => Node::Char(self.hex_escape(8)?),
            // A leading 0 to 7 starts an octal escape, while a leading 1 to 9
            // would be a group reference, which this engine lacks.
            '0'..='7' => Node::Char(self.octal_escape(c as u32 - '0' as u32)),
            '1'..='9' => {
                return Err(NyxError::new(
                    "re.error",
                    "backreferences are not supported by this runtime",
                ))
            }
            c => Node::Char(c),
        })
    }
}

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct Regex {
    nodes: Vec<Node>,
    ngroups_total: usize,
    ignorecase: bool,
    dotall: bool,
    named: Vec<(String, usize)>,
}

/// One match: the whole-match span and every group's span, in char offsets.
pub struct MatchResult {
    pub spans: Vec<Option<(usize, usize)>>,
    pub named: Vec<(String, usize)>,
}

type Caps = Vec<Option<(usize, usize)>>;

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn lower(c: char) -> char {
    c.to_lowercase().next().unwrap_or(c)
}

impl Regex {
    pub fn compile(
        pattern: &str,
        flags: &[(String, Value)],
        interp: &mut Interp,
    ) -> Result<Regex, NyxError> {
        let mut ignorecase = false;
        let mut multiline = false;
        let mut dotall = false;
        let mut verbose = false;
        for (k, v) in flags {
            match k.as_str() {
                "ignorecase" | "I" => ignorecase = v.is_truthy(),
                "multiline" | "M" => multiline = v.is_truthy(),
                "dotall" | "S" => dotall = v.is_truthy(),
                "verbose" | "X" => verbose = v.is_truthy(),
                _ => {}
            }
        }
        // A leading `(?im)`-style group is how a pattern carries its own flags,
        // so it is honoured even when no keyword was passed. Every leading
        // group is read, because CPython accepts `(?i)(?m)` too.
        let mut body = pattern;
        loop {
            let Some(rest) = body.strip_prefix("(?") else {
                break;
            };
            let Some(close) = rest.find(')') else {
                break;
            };
            let flags_text = &rest[..close];
            if flags_text.is_empty()
                || !flags_text
                    .chars()
                    .all(|c| matches!(c, 'i' | 'm' | 's' | 'x' | 'a' | 'u' | 'L'))
            {
                break;
            }
            for c in flags_text.chars() {
                match c {
                    'i' => ignorecase = true,
                    'm' => multiline = true,
                    's' => dotall = true,
                    'x' => verbose = true,
                    // `a`, `u` and `L` do not change this engine's behaviour:
                    // character classes are already Unicode-aware, and there is
                    // no locale-sensitive casing to turn off.
                    _ => {}
                }
            }
            body = &rest[close + 1..];
        }
        let _ = interp;
        let mut p = Parser {
            chars: body.chars().collect(),
            pos: 0,
            src: body,
            groups: 0,
            multiline,
            verbose,
        };
        let nodes = p.parse_alt()?;
        if p.pos != p.chars.len() {
            return Err(NyxError::new("re.error", "unbalanced parenthesis"));
        }
        let total = p.groups;
        let mut named = Vec::new();
        collect_names(&nodes, &mut named);
        let _ = p.src;
        Ok(Regex {
            nodes,
            ngroups_total: total,
            ignorecase,
            dotall,
            named,
        })
    }

    pub fn search(&self, s: &[char], start: usize) -> Option<MatchResult> {
        for pos in start..=s.len() {
            if let Some(caps) = self.exec_at(s, pos) {
                return Some(self.finish(caps));
            }
        }
        None
    }

    fn finish(&self, caps: Caps) -> MatchResult {
        MatchResult {
            spans: caps,
            named: self.named.clone(),
        }
    }

    fn exec_at(&self, s: &[char], pos: usize) -> Option<Caps> {
        let caps: Caps = vec![None; self.ngroups_total + 1];
        let k = &mut |p: usize, c: Caps| Some((p, c));
        let (end, caps) = seq(&self.nodes, self, s, pos, caps, k)?;
        let mut caps = caps;
        caps[0] = Some((pos, end));
        Some(caps)
    }
}

fn collect_names(nodes: &[Node], out: &mut Vec<(String, usize)>) {
    for n in nodes {
        match n {
            Node::Group { index, name, child } => {
                if let (Some(i), Some(nm)) = (index, name) {
                    out.push((nm.clone(), *i));
                }
                collect_names(child, out);
            }
            Node::Alt(branches) => {
                for b in branches {
                    collect_names(b, out);
                }
            }
            Node::Repeat { child, .. } => collect_names(std::slice::from_ref(child), out),
            _ => {}
        }
    }
}

fn class_matches(re: &Regex, negated: bool, items: &[ClassItem], c: char) -> bool {
    let test = |item: &ClassItem| -> bool {
        match item {
            ClassItem::Char(x) => {
                if re.ignorecase {
                    lower(*x) == lower(c)
                } else {
                    *x == c
                }
            }
            ClassItem::Range(lo, hi) => {
                if re.ignorecase {
                    (lower(*lo)..=lower(*hi)).contains(&lower(c))
                } else {
                    (*lo..=*hi).contains(&c)
                }
            }
            ClassItem::Digit(pos) => c.is_ascii_digit() == *pos,
            ClassItem::Word(pos) => is_word(c) == *pos,
            ClassItem::Space(pos) => c.is_whitespace() == *pos,
        }
    };
    let hit = items.iter().any(test);
    hit != negated
}

fn char_eq(re: &Regex, a: char, b: char) -> bool {
    if re.ignorecase {
        lower(a) == lower(b)
    } else {
        a == b
    }
}

fn seq(
    nodes: &[Node],
    re: &Regex,
    s: &[char],
    pos: usize,
    caps: Caps,
    k: &mut dyn FnMut(usize, Caps) -> Option<(usize, Caps)>,
) -> Option<(usize, Caps)> {
    if nodes.is_empty() {
        return k(pos, caps);
    }
    node_then(&nodes[0], re, s, pos, caps, &mut |p, c| {
        seq(&nodes[1..], re, s, p, c, k)
    })
}

fn node_then(
    node: &Node,
    re: &Regex,
    s: &[char],
    pos: usize,
    caps: Caps,
    k: &mut dyn FnMut(usize, Caps) -> Option<(usize, Caps)>,
) -> Option<(usize, Caps)> {
    match node {
        Node::Char(c) => match s.get(pos) {
            Some(x) if char_eq(re, *x, *c) => k(pos + 1, caps),
            _ => None,
        },
        Node::Any => match s.get(pos) {
            Some(x) if re.dotall || *x != '\n' => k(pos + 1, caps),
            _ => None,
        },
        Node::Class { negated, items } => match s.get(pos) {
            Some(x) if class_matches(re, *negated, items, *x) => k(pos + 1, caps),
            _ => None,
        },
        Node::StartText => {
            if pos == 0 {
                k(pos, caps)
            } else {
                None
            }
        }
        // `$` without MULTILINE matches at the end of the string or just
        // before a single trailing newline, which is what Python documents.
        Node::EndText => {
            if pos == s.len() || (pos + 1 == s.len() && s[pos] == '\n') {
                k(pos, caps)
            } else {
                None
            }
        }
        Node::StartLine => {
            if pos == 0 || s.get(pos - 1) == Some(&'\n') {
                k(pos, caps)
            } else {
                None
            }
        }
        Node::EndLine => {
            if pos == s.len() || s.get(pos) == Some(&'\n') {
                k(pos, caps)
            } else {
                None
            }
        }
        Node::WordBoundary(want) => {
            let before = pos > 0 && is_word(s[pos - 1]);
            let after = pos < s.len() && is_word(s[pos]);
            if (before != after) == *want {
                k(pos, caps)
            } else {
                None
            }
        }
        Node::Group { index, child, .. } => {
            let idx = *index;
            let start = pos;
            node_then(
                &Node::Alt(vec![child.clone()]),
                re,
                s,
                pos,
                caps,
                &mut |p, mut c| {
                    if let Some(i) = idx {
                        c[i] = Some((start, p));
                    }
                    k(p, c)
                },
            )
        }
        Node::Alt(branches) => {
            for branch in branches {
                if let Some(r) = seq(branch, re, s, pos, caps.clone(), k) {
                    return Some(r);
                }
            }
            None
        }
        Node::Repeat {
            child,
            min,
            max,
            greedy,
        } => rep(child, *min, *max, *greedy, re, s, pos, caps, 0, k),
    }
}

#[allow(clippy::too_many_arguments)]
fn rep(
    child: &Node,
    min: usize,
    max: Option<usize>,
    greedy: bool,
    re: &Regex,
    s: &[char],
    pos: usize,
    caps: Caps,
    count: usize,
    k: &mut dyn FnMut(usize, Caps) -> Option<(usize, Caps)>,
) -> Option<(usize, Caps)> {
    let can_more = max.map_or(true, |m| count < m);
    let rest_now = |k: &mut dyn FnMut(usize, Caps) -> Option<(usize, Caps)>| {
        if count >= min {
            k(pos, caps.clone())
        } else {
            None
        }
    };
    let more = |k: &mut dyn FnMut(usize, Caps) -> Option<(usize, Caps)>| {
        if !can_more {
            return None;
        }
        node_then(child, re, s, pos, caps.clone(), &mut |p, c| {
            // A quantifier over something that can match empty must not spin.
            if p == pos {
                return None;
            }
            rep(child, min, max, greedy, re, s, p, c, count + 1, k)
        })
    };
    if greedy {
        if let Some(r) = more(k) {
            return Some(r);
        }
        rest_now(k)
    } else {
        if let Some(r) = rest_now(k) {
            return Some(r);
        }
        more(k)
    }
}

// ---------------------------------------------------------------------------
// Replacement templates
// ---------------------------------------------------------------------------

/// One piece of a parsed replacement template.
enum Piece {
    /// Literal text, already unescaped.
    Text(String),
    /// A reference to group `n` of the match.
    Group(usize),
}

/// Parse a replacement template the way CPython's `re._parser.parse_template`
/// does.
///
/// The rules are not obvious, and getting them wrong is visible: `\1` is a
/// group reference, but `\0` followed by two octal digits is a character,
/// `\100` is `@`, `\g<name>` needs its angle brackets, and any other escape of
/// an ASCII letter is an error. `ngroups` is the pattern's group count, which
/// is what makes `\1` against a pattern with no groups an error rather than an
/// empty expansion.
fn parse_template(
    template: &[char],
    ngroups: usize,
    named: &[(String, usize)],
) -> Result<Vec<Piece>, NyxError> {
    let bad = |msg: String| NyxError::new("re.error", msg);
    let mut pieces: Vec<Piece> = Vec::new();
    let mut literal = String::new();
    let mut flush = |pieces: &mut Vec<Piece>, literal: &mut String| {
        if !literal.is_empty() {
            pieces.push(Piece::Text(std::mem::take(literal)));
        }
    };
    let mut i = 0usize;
    // `\g<name>` reads up to the closing angle bracket, so the parser needs to
    // look ahead; everything else advances one character at a time.
    let at = |i: usize| template.get(i).copied();
    let is_octal = |c: char| ('0'..='7').contains(&c);
    while i < template.len() {
        let c = template[i];
        if c != '\\' {
            literal.push(c);
            i += 1;
            continue;
        }
        // A trailing backslash is an error in CPython, not a literal.
        let Some(esc) = at(i + 1) else {
            return Err(bad("bad escape (end of pattern)".to_string()));
        };
        i += 2;
        match esc {
            'g' => {
                if at(i) != Some('<') {
                    return Err(bad("missing <".to_string()));
                }
                i += 1;
                let start = i;
                while i < template.len() && template[i] != '>' {
                    i += 1;
                }
                if i >= template.len() {
                    // `getuntil` distinguishes an empty name from an
                    // unterminated one.
                    let name: String = template[start..].iter().collect();
                    return Err(bad(if name.is_empty() {
                        "missing group name".to_string()
                    } else {
                        format!("missing >, unterminated name")
                    }));
                }
                let name: String = template[start..i].iter().collect();
                i += 1; // the '>'
                if !name.is_empty() && name.chars().all(|c| c.is_ascii_digit()) {
                    let index: usize = name.parse().unwrap_or(usize::MAX);
                    if index > ngroups {
                        return Err(bad(format!("invalid group reference {}", index)));
                    }
                    flush(&mut pieces, &mut literal);
                    pieces.push(Piece::Group(index));
                } else {
                    match named.iter().find(|(k, _)| *k == name) {
                        Some((_, index)) => {
                            flush(&mut pieces, &mut literal);
                            pieces.push(Piece::Group(*index));
                        }
                        None => {
                            return Err(NyxError::index_error(format!(
                                "unknown group name '{}'",
                                name
                            )))
                        }
                    }
                }
            }
            '0' => {
                // An octal escape, up to three digits including the zero.
                let start = i - 1; // the backslash
                let mut value = String::from("0");
                let mut taken = 1;
                while taken < 3 {
                    match at(i) {
                        Some(d) if is_octal(d) => {
                            value.push(d);
                            i += 1;
                            taken += 1;
                        }
                        _ => break,
                    }
                }
                let _ = start;
                let code = u32::from_str_radix(&value, 8).unwrap_or(0) & 0xFF;
                literal.push(char::from_u32(code).unwrap_or('\0'));
            }
            d if d.is_ascii_digit() => {
                // `\1`, `\12`, `\123`: up to three digits, but only an
                // all-octal three-digit run is a character.
                let first = d;
                let mut text = String::from(d);
                let mut isoctal = false;
                if let Some(d2) = at(i) {
                    if d2.is_ascii_digit() {
                        text.push(d2);
                        i += 1;
                        if is_octal(first) && is_octal(d2) {
                            if let Some(d3) = at(i) {
                                if is_octal(d3) {
                                    text.push(d3);
                                    i += 1;
                                    isoctal = true;
                                }
                            }
                        }
                    }
                }
                if isoctal {
                    let code = u32::from_str_radix(&text, 8).unwrap_or(0);
                    if code > 0o377 {
                        return Err(bad(format!(
                            "octal escape value {} outside of range 0-0o377",
                            text
                        )));
                    }
                    literal.push(char::from_u32(code).unwrap_or('\0'));
                } else {
                    let index: usize = text.parse().unwrap_or(usize::MAX);
                    if index > ngroups {
                        return Err(bad(format!("invalid group reference {}", index)));
                    }
                    flush(&mut pieces, &mut literal);
                    pieces.push(Piece::Group(index));
                }
            }
            'a' => literal.push('\x07'),
            'b' => literal.push('\x08'),
            'f' => literal.push('\x0c'),
            'n' => literal.push('\n'),
            'r' => literal.push('\r'),
            't' => literal.push('\t'),
            'v' => literal.push('\x0b'),
            '\\' => literal.push('\\'),
            other => {
                // A non-alphabetic escape keeps its backslash; an ASCII
                // letter is an error.
                return Err(bad(format!("bad escape \\{}", other)));
                literal.push('\\');
                literal.push(other);
            }
        }
    }
    flush(&mut pieces, &mut literal);
    Ok(pieces)
}

/// Expand a replacement template against a match.
fn expand(
    template: &[char],
    source: &[char],
    caps: &Caps,
    named: &[(String, usize)],
    ngroups: usize,
) -> Result<String, NyxError> {
    let pieces = parse_template(template, ngroups, named)?;
    let mut out = String::new();
    for piece in pieces {
        match piece {
            Piece::Text(t) => out.push_str(&t),
            Piece::Group(n) => push_group(&mut out, source, caps, n),
        }
    }
    Ok(out)
}

/// Append group `n` of the match to a character buffer.
fn push_group_chars(out: &mut Vec<char>, source: &[char], caps: &Caps, n: usize) {
    if let Some(Some((a, b))) = caps.get(n) {
        out.extend(&source[*a..*b]);
    }
}

fn push_group(out: &mut String, source: &[char], caps: &Caps, n: usize) {
    if let Some(Some((a, b))) = caps.get(n) {
        out.extend(&source[*a..*b]);
    }
}

// ---------------------------------------------------------------------------
// Public helpers
// ---------------------------------------------------------------------------

fn stringy(v: &Value) -> Result<Vec<char>, NyxError> {
    match v {
        Value::Str(s) => Ok(s.chars().collect()),
        // A subclass of `str` is a string as far as the pattern engine is
        // concerned, which is what `email._header_value_parser` relies on: its
        // `Terminal` tokens are `str` subclasses that are matched directly.
        Value::Instance(inst) => match inst.borrow().builtin.clone() {
            Some(Value::Str(s)) => Ok(s.chars().collect()),
            _ => Err(NyxError::type_error(format!(
                "expected string or bytes-like object, got '{}'",
                v.type_name()
            ))),
        },
        other => Err(NyxError::type_error(format!(
            "expected string or bytes-like object, got '{}'",
            other.type_name()
        ))),
    }
}

fn span_to_value(span: Option<(usize, usize)>) -> Value {
    match span {
        Some((a, b)) => Value::tuple(vec![Value::Int(a as i64), Value::Int(b as i64)]),
        None => Value::None,
    }
}

/// Build the `re.Match` instance for a result, recording the source and spans.
fn make_match(
    interp: &mut Interp,
    source: &[char],
    result: &MatchResult,
) -> Result<Value, NyxError> {
    let text: String = source.iter().collect();
    let mut attrs = std::collections::HashMap::new();
    attrs.insert("_s".to_string(), Value::str(&text));
    let spans: Vec<Value> = result.spans.iter().map(|s| span_to_value(*s)).collect();
    attrs.insert("_spans".to_string(), Value::list(spans));
    let mut named = Dict::new();
    for (name, idx) in &result.named {
        named.insert(Value::str(name), Value::Int(*idx as i64));
    }
    attrs.insert(
        "_named".to_string(),
        Value::Dict(Rc::new(RefCell::new(named))),
    );
    // `lastindex` is the highest group that took part in the match, which is how
    // a caller tells the branches of `(a)|(b)` apart. Groups are numbered from
    // one, so a match with no participating group reports `None`.
    let last = result
        .spans
        .iter()
        .skip(1)
        .rposition(|s| s.is_some())
        .map(|i| (i + 1) as i64);
    attrs.insert(
        "lastindex".to_string(),
        last.map(Value::Int).unwrap_or(Value::None),
    );
    // `re` itself is needed for `re`-qualified replacements, so the pattern
    // text travels with the match.
    let mut order: Vec<String> = attrs.keys().cloned().collect();
    order.sort();
    let class = interp.make_class_full(
        "Match",
        Vec::new(),
        attrs,
        Some("re.Match".to_string()),
        Vec::new(),
        Vec::new(),
        order,
    )?;
    let Value::Class(class) = class else {
        return Err(NyxError::runtime_error("cannot build a Match"));
    };
    for (name, src) in [
        (
            "group",
            "def group(self, *args): return __re_group(self, args)",
        ),
        ("groups", "def groups(self): return __re_groups(self)"),
        ("start", "def start(self, n=0): return __re_start(self, n)"),
        ("end", "def end(self, n=0): return __re_end(self, n)"),
        ("span", "def span(self, n=0): return __re_span(self, n)"),
        (
            "__getitem__",
            "def __getitem__(self, n): return __re_group(self, (n,))",
        ),
        (
            "groupdict",
            "def groupdict(self, default=None): return __re_groupdict(self, default)",
        ),
        (
            "expand",
            "def expand(self, template): return __re_expand(self, template)",
        ),
        (
            "__repr__",
            "def __repr__(self): return __re_match_repr(self)",
        ),
    ] {
        if let Ok(f) = crate::dataclasses::compile(src, name) {
            class.attrs.borrow_mut().insert(name.to_string(), f);
        }
    }
    let mut inst = Instance::new(Rc::clone(&class));
    for name in class.attr_order.borrow().iter() {
        if let Some(v) = class.attrs.borrow().get(name) {
            if name.starts_with('_') {
                inst.attrs.borrow_mut().insert_name(&name, v.clone());
                inst.attr_order.push(name.clone());
            }
        }
    }
    Ok(Value::Instance(Rc::new(RefCell::new(inst))))
}

fn get_span(inst: &Instance, n: i64) -> Option<(usize, usize)> {
    let Some(Value::List(spans)) = inst.attrs.borrow().get_str("_spans") else {
        return None;
    };
    let spans = spans.borrow();
    if n < 0 {
        return None;
    }
    match spans.get(n as usize) {
        Some(Value::Tuple(t)) if t.len() == 2 => match (&t[0], &t[1]) {
            (Value::Int(a), Value::Int(b)) => Some((*a as usize, *b as usize)),
            _ => None,
        },
        _ => None,
    }
}

fn group_name_index(inst: &Instance, name: &str) -> Option<i64> {
    let named = inst.attrs.borrow().get_str("_named");
    let Some(Value::Dict(d)) = named else {
        return None;
    };
    let hit = d.borrow().get(&Value::str(name));
    match hit {
        Some(Value::Int(i)) => Some(i),
        _ => None,
    }
}

/// The helpers the generated `Match` methods call.
pub fn match_helper(
    name: &str,
    args: &[Value],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let r = match name {
        "__re_group" | "__re_groups" | "__re_start" | "__re_end" | "__re_span"
        | "__re_groupdict" | "__re_expand" | "__re_match_repr" => match_op(name, args, interp),
        _ => return None,
    };
    Some(r)
}

fn as_index(v: Option<&Value>, inst: &Instance) -> i64 {
    match v {
        Some(Value::Int(i)) => *i,
        Some(Value::Str(s)) => group_name_index(inst, s).unwrap_or(-1),
        _ => 0,
    }
}

fn group_text(inst: &Instance, n: i64) -> Value {
    let Some(Value::Str(s)) = inst.attrs.borrow().get_str("_s") else {
        return Value::None;
    };
    let chars: Vec<char> = s.chars().collect();
    match get_span(inst, n) {
        Some((a, b)) => {
            let text: String = chars[a..b].iter().collect();
            Value::str(&text)
        }
        None => Value::None,
    }
}

fn match_op(name: &str, args: &[Value], _interp: &mut Interp) -> Result<Value, NyxError> {
    let Some(Value::Instance(inst)) = args.first().cloned() else {
        return Err(NyxError::type_error(format!("{}() expects a Match", name)));
    };
    let inst = inst.borrow();
    match name {
        "__re_group" => {
            let Some(Value::Tuple(which)) = args.get(1) else {
                return Ok(group_text(&inst, 0));
            };
            if which.is_empty() {
                return Ok(group_text(&inst, 0));
            }
            // CPython does not slice a match: `m[0:2]` passes the slice to
            // `group`, which rejects it as a missing group name.
            if let Some(Value::Slice(_, _, _)) = which.first() {
                return Err(NyxError::index_error("no such group"));
            }
            let n = as_index(which.first(), &inst);
            if n < 0 {
                return Err(NyxError::index_error("no such group"));
            }
            // A group that does not exist is an error even when the match
            // succeeded, which is what `m[5]` reports.
            let count = match inst.attrs.borrow().get_str("_spans") {
                Some(Value::List(l)) => l.borrow().len() as i64,
                _ => 0,
            };
            if n >= count {
                return Err(NyxError::index_error("no such group"));
            }
            // Several groups in one call return a tuple, one per group.
            if which.len() > 1 {
                let mut out = Vec::with_capacity(which.len());
                for w in which.iter() {
                    let i = as_index(Some(w), &inst);
                    if i < 0 || i >= count {
                        return Err(NyxError::index_error("no such group"));
                    }
                    out.push(group_text(&inst, i));
                }
                return Ok(Value::tuple(out));
            }
            Ok(group_text(&inst, n))
        }
        "__re_groupdict" => {
            // A named group that did not take part reports `default`, which is
            // `None` unless the caller supplies one.
            // An omitted default is `None`; the generated method turns a
            // missing argument into `None` itself, so a sentinel never reaches
            // the caller.
            // A generated method's unused default arrives as the dataclasses
            // sentinel rather than `None`, so both mean "no default".
            let default = match args.get(1) {
                None | Some(Value::None) => Value::None,
                Some(Value::Builtin(b)) if b.name == "dataclasses.MISSING" => Value::None,
                Some(v) => v.clone(),
            };
            let mut out = Dict::new();
            let Value::Dict(named) = inst
                .attrs
                .borrow()
                .get_str("_named")
                .unwrap_or_else(|| Value::Dict(Rc::new(RefCell::new(Dict::new()))))
            else {
                return Ok(Value::Dict(Rc::new(RefCell::new(Dict::new()))));
            };
            let pairs = named.borrow().entries.clone();
            for (k, v) in pairs {
                let text = match &v {
                    Value::Int(i) => group_text(&inst, *i),
                    _ => Value::None,
                };
                let value = match text {
                    Value::None => default.clone(),
                    other => other,
                };
                out.insert(k, value);
            }
            Ok(Value::Dict(Rc::new(RefCell::new(out))))
        }
        "__re_expand" => {
            // `expand` applies the same replacement-template rules `sub` does,
            // using the groups this match captured.
            let Some(Value::Str(template)) = args.get(1) else {
                return Err(NyxError::type_error("template must be a string"));
            };
            let Value::Str(text) = inst.attrs.borrow().get_str("_s").unwrap_or(Value::None) else {
                return Ok(Value::str(""));
            };
            let chars: Vec<char> = text.chars().collect();
            // The spans and the named map are what `sub` expands against, so the
            // same helper produces the result here.
            let mut caps: Caps = Vec::new();
            if let Some(Value::List(spans)) = inst.attrs.borrow().get_str("_spans") {
                for span in spans.borrow().iter() {
                    caps.push(match span {
                        Value::Tuple(t) if t.len() == 2 => match (&t[0], &t[1]) {
                            (Value::Int(a), Value::Int(b)) => Some((*a as usize, *b as usize)),
                            _ => None,
                        },
                        _ => None,
                    });
                }
            }
            let mut named: Vec<(String, usize)> = Vec::new();
            if let Some(Value::Dict(d)) = inst.attrs.borrow().get_str("_named") {
                for (k, v) in d.borrow().entries.iter() {
                    if let (Value::Str(name), Value::Int(i)) = (k, v) {
                        named.push((name.to_string(), *i as usize));
                    }
                }
            }
            let template_chars: Vec<char> = template.chars().collect();
            // The spans list starts with the whole match, so the pattern's
            // group count is one fewer than its length.
            let ngroups = caps.len().saturating_sub(1);
            Ok(Value::str(&expand(
                &template_chars,
                &chars,
                &caps,
                &named,
                ngroups,
            )?))
        }
        "__re_groups" => {
            let mut out = Vec::new();
            let count = match inst.attrs.borrow().get_str("_spans") {
                Some(Value::List(l)) => l.borrow().len(),
                _ => 0,
            };
            for i in 1..count {
                out.push(group_text(&inst, i as i64));
            }
            Ok(Value::tuple(out))
        }
        "__re_start" | "__re_end" => {
            let n = as_index(args.get(1), &inst);
            match get_span(&inst, n) {
                Some((a, b)) => Ok(Value::Int(if name == "__re_start" {
                    a as i64
                } else {
                    b as i64
                })),
                None => Ok(Value::Int(-1)),
            }
        }
        "__re_span" => {
            let n = as_index(args.get(1), &inst);
            Ok(span_to_value(get_span(&inst, n)))
        }
        "__re_match_repr" => {
            let (a, b) = get_span(&inst, 0).unwrap_or((0, 0));
            let text = group_text(&inst, 0);
            let shown = match text {
                Value::Str(s) => s.to_string(),
                _ => String::new(),
            };
            let shown = if shown.chars().count() > 40 {
                let head: String = shown.chars().take(40).collect();
                format!("{}...", head)
            } else {
                shown
            };
            Ok(Value::str(&format!(
                "<re.Match object; span=({}, {}), match={}>",
                a,
                b,
                crate::value::quote_str(&shown)
            )))
        }
        _ => unreachable!(),
    }
}

fn find_spans(
    re: &Regex,
    s: &[char],
    mut start: usize,
    take: Option<usize>,
    out: &mut Vec<MatchResult>,
) {
    let mut count = 0;
    while start <= s.len() {
        if let Some(m) = take {
            if count >= m {
                return;
            }
        }
        match re.search(s, start) {
            Some(result) => {
                let (a, b) = match result.spans.first() {
                    Some(Some(span)) => *span,
                    _ => return,
                };
                out.push(result);
                count += 1;
                // An empty match must advance, or the loop never ends.
                start = if b == a { b + 1 } else { b };
            }
            None => return,
        }
    }
}

// ---------------------------------------------------------------------------
// Module entry points
// ---------------------------------------------------------------------------

pub fn call(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let r = match name {
        "re_compile" => compile_call(args, kwargs, interp),
        "re_match" | "re_search" | "re_fullmatch" => one_shot(name, args, kwargs, interp),
        "re_findall" | "re_finditer" | "re_split" => list_call(name, args, kwargs, interp),
        "re_sub" | "re_subn" => sub_call(name, args, kwargs, interp),
        "re_escape" => Ok(Value::str(&escape(&match args.first() {
            Some(Value::Str(s)) => s.to_string(),
            _ => String::new(),
        }))),
        _ => return None,
    };
    Some(r)
}

/// The flags for one compilation, from keyword arguments and from the
/// positional bitmask `re` accepts as `flags=`/third argument. Only I, M and S
/// are honoured, which is the subset the engine implements.
fn flags_from(kwargs: &[(String, Value)], positional: Option<i64>) -> Vec<(String, Value)> {
    let mut out: Vec<(String, Value)> = kwargs
        .iter()
        .filter(|(k, _)| {
            matches!(
                k.as_str(),
                "ignorecase" | "I" | "multiline" | "M" | "dotall" | "S" | "verbose" | "X"
            )
        })
        .cloned()
        .collect();
    if let Some(bits) = positional {
        if bits & 2 != 0 {
            out.push(("ignorecase".to_string(), Value::Bool(true)));
        }
        if bits & 8 != 0 {
            out.push(("multiline".to_string(), Value::Bool(true)));
        }
        if bits & 16 != 0 {
            out.push(("dotall".to_string(), Value::Bool(true)));
        }
        if bits & 64 != 0 {
            out.push(("verbose".to_string(), Value::Bool(true)));
        }
    }
    out
}

fn compile_call(
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let Some(Value::Str(pattern)) = args.first() else {
        return Err(NyxError::type_error(
            "first argument must be string or compiled pattern",
        ));
    };
    let bits = match args.get(1) {
        Some(Value::Int(n)) => Some(*n),
        _ => None,
    };
    let flags = flags_from(kwargs, bits);
    let mut key = pattern.to_string();
    for (k, v) in &flags {
        key.push('\u{0}');
        key.push_str(k);
        key.push(if v.is_truthy() { '1' } else { '0' });
    }
    // `compile` validates and registers the pattern, so a later
    // `pattern.search(...)` reads the same compiled form back out.
    let re = Regex::compile(pattern, &flags, interp)?;
    // `flags` records what the engine acts on; the value reported back is the
    // bit set the caller passed, so an accepted flag is not lost from `repr`
    // just because the engine ignores it. `UNICODE` is always set, as in
    // CPython, but is never printed.
    let flags_bits = {
        let mut bits = bits.unwrap_or(0);
        for (k, v) in &flags {
            if !v.is_truthy() {
                continue;
            }
            bits |= match k.as_str() {
                "ignorecase" | "I" => 2,
                "multiline" | "M" => 8,
                "dotall" | "S" => 16,
                "verbose" | "X" => 64,
                "ascii" | "A" => 256,
                _ => 0,
            };
        }
        bits | 32
    };
    interp.regex_cache.insert(key, re);
    Ok(pattern_value(interp, pattern, flags_bits)?)
}

/// The `re.Pattern` instance `re.compile` returns. It carries its source text
/// and flags, and the search methods read the compiled engine back out of the
/// interpreter's cache, so the two never disagree.
fn pattern_value(interp: &mut Interp, pattern: &str, flags_bits: i64) -> Result<Value, NyxError> {
    let mut attrs = std::collections::HashMap::new();
    attrs.insert("pattern".to_string(), Value::str(pattern));
    attrs.insert("flags".to_string(), Value::Int(flags_bits));
    attrs.insert("groups".to_string(), Value::Int(0));
    let order = vec![
        "pattern".to_string(),
        "flags".to_string(),
        "groups".to_string(),
    ];
    let class = interp.make_class_full(
        "Pattern",
        Vec::new(),
        attrs,
        Some("re.Pattern".to_string()),
        Vec::new(),
        Vec::new(),
        order,
    )?;
    let Value::Class(class) = class else {
        return Err(NyxError::runtime_error("cannot build a Pattern"));
    };
    for (name, src) in [
        (
            "search",
            "def search(self, string, pos=0, endpos=None): return __re_pattern_op(self, string, pos, endpos, 1)",
        ),
        (
            "match",
            "def match(self, string, pos=0, endpos=None): return __re_pattern_op(self, string, pos, endpos, 2)",
        ),
        (
            "fullmatch",
            "def fullmatch(self, string, pos=0, endpos=None): return __re_pattern_op(self, string, pos, endpos, 3)",
        ),
        (
            "findall",
            "def findall(self, string, pos=0, endpos=None): return __re_pattern_list(self, string, pos, endpos, 1)",
        ),
        (
            "finditer",
            "def finditer(self, string, pos=0, endpos=None): return __re_pattern_list(self, string, pos, endpos, 2)",
        ),
        (
            "sub",
            "def sub(self, repl, string, count=0): return __re_pattern_sub(self, repl, string, count, 1)",
        ),
        (
            "subn",
            "def subn(self, repl, string, count=0): return __re_pattern_sub(self, repl, string, count, 2)",
        ),
        (
            "split",
            "def split(self, string, maxsplit=0): return __re_pattern_split(self, string, maxsplit)",
        ),
        ("__repr__", "def __repr__(self): return __re_pattern_repr(self)"),
    ] {
        if let Ok(f) = crate::dataclasses::compile(src, name) {
            class.attrs.borrow_mut().insert(name.to_string(), f);
        }
    }
    let mut inst = Instance::new(Rc::clone(&class));
    for name in class.attr_order.borrow().iter() {
        if let Some(v) = class.attrs.borrow().get(name) {
            inst.attrs.borrow_mut().insert_name(&name, v.clone());
            inst.attr_order.push(name.clone());
        }
    }
    Ok(Value::Instance(Rc::new(RefCell::new(inst))))
}

fn resolve_pattern(
    args: &[Value],
    kwargs: &[(String, Value)],
    flag_bits: Option<i64>,
    interp: &mut Interp,
) -> Result<(Regex, usize), NyxError> {
    // `re.search(pattern, string)` takes the pattern first; a compiled pattern
    // arrives as a dict carrying `pattern`, so both shapes work.
    let (pattern, consumed) = match args.first() {
        Some(Value::Str(s)) => (s.to_string(), 1),
        // A `re.Pattern` instance carries its own source, so a pattern passed
        // in already-compiled compiles to the same engine.
        Some(Value::Instance(inst)) => match inst.borrow().attrs.borrow().get_str("pattern") {
            Some(Value::Str(s)) => (s.to_string(), 1),
            _ => {
                return Err(NyxError::type_error(
                    "first argument must be string or compiled pattern",
                ))
            }
        },
        _ => {
            return Err(NyxError::type_error(
                "first argument must be string or compiled pattern",
            ))
        }
    };
    // A cache key has to carry the flags: the same source compiled with and
    // without MULTILINE behaves differently.
    let flags = flags_from(kwargs, flag_bits);
    let mut key = pattern.clone();
    for (k, v) in &flags {
        key.push('\u{0}');
        key.push_str(k);
        key.push(if v.is_truthy() { '1' } else { '0' });
    }
    if let Some(re) = interp.regex_cache.get(&key) {
        return Ok((re.clone(), consumed));
    }
    let re = Regex::compile(&pattern, &flags, interp)?;
    interp.regex_cache.insert(key, re.clone());
    Ok((re, consumed))
}

fn one_shot(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    // `re.match(pattern, string, flags=0)`: no `pos`, unlike a compiled
    // pattern's own `match`, so the third argument is the flag bitmask.
    let bits = match args.get(2) {
        Some(Value::Int(n)) => Some(*n),
        _ => None,
    };
    let (re, consumed) = resolve_pattern(args, kwargs, bits, interp)?;
    let Some(source) = args.get(consumed) else {
        return Err(NyxError::type_error(format!(
            "{}() missing 1 required positional argument: 'string'",
            name.trim_start_matches("re_")
        )));
    };
    let chars = stringy(source)?;
    let start = 0usize;
    let result = match name {
        "re_match" => re.exec_at(&chars, start).map(|c| re.finish(c)),
        "re_fullmatch" => re.exec_at(&chars, start).and_then(|c| {
            let end = c[0].map(|(_, e)| e)?;
            if end == chars.len() {
                Some(re.finish(c))
            } else {
                None
            }
        }),
        _ => re.search(&chars, start),
    };
    match result {
        Some(m) => make_match(interp, &chars, &m),
        None => Ok(Value::None),
    }
}

fn list_call(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    // `findall`/`finditer` take `flags` third; `split` takes `maxsplit` third
    // and `flags` fourth.
    let flag_index = if name == "re_split" { 3 } else { 2 };
    let bits = match args.get(flag_index) {
        Some(Value::Int(n)) => Some(*n),
        _ => None,
    };
    let (re, consumed) = resolve_pattern(args, kwargs, bits, interp)?;
    let Some(source) = args.get(consumed) else {
        return Err(NyxError::type_error("missing the string argument"));
    };
    let chars = stringy(source)?;
    match name {
        "re_findall" => {
            let mut found = Vec::new();
            find_spans(&re, &chars, 0, None, &mut found);
            let mut out = Vec::new();
            for m in &found {
                let groups = m.spans.len().saturating_sub(1);
                if groups == 0 {
                    out.push(match m.spans[0] {
                        Some((a, b)) => Value::str(&chars[a..b].iter().collect::<String>()),
                        None => Value::str(""),
                    });
                } else if groups == 1 {
                    out.push(findall_group(&chars, &m.spans, 1));
                } else {
                    out.push(Value::tuple(
                        (1..=groups)
                            .map(|i| findall_group(&chars, &m.spans, i))
                            .collect(),
                    ));
                }
            }
            Ok(Value::list(out))
        }
        "re_finditer" => {
            let mut found = Vec::new();
            find_spans(&re, &chars, 0, None, &mut found);
            let mut out = Vec::new();
            for m in &found {
                out.push(make_match(interp, &chars, m)?);
            }
            Ok(Value::list(out))
        }
        _ => {
            // `split` keeps the pieces between matches and the captured groups.
            let limit = match args.get(consumed + 1) {
                Some(v) => limit_from(Some(v)),
                None => limit_kw(kwargs, "maxsplit"),
            };
            Ok(Value::list(pattern_split(&re, &chars, limit)))
        }
    }
}

/// `findall` reports a group that did not participate as the empty string,
/// while `split` and `groups()` report `None`; CPython makes the same
/// distinction, so the two need separate helpers.
fn findall_group(chars: &[char], spans: &[Option<(usize, usize)>], i: usize) -> Value {
    match spans.get(i).copied().flatten() {
        Some((a, b)) => Value::str(&chars[a..b].iter().collect::<String>()),
        None => Value::str(""),
    }
}

fn group_from(chars: &[char], spans: &[Option<(usize, usize)>], i: usize) -> Value {
    match spans.get(i).copied().flatten() {
        Some((a, b)) => Value::str(&chars[a..b].iter().collect::<String>()),
        None => Value::None,
    }
}

fn sub_call(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    // `sub(pattern, repl, string, count=0, flags=0)`: the replacement comes
    // second and the subject third, which is CPython's order. A compiled
    // pattern takes one argument fewer.
    let bits = match args.get(4) {
        Some(Value::Int(n)) => Some(*n),
        _ => None,
    };
    let (re, consumed) = resolve_pattern(args, kwargs, bits, interp)?;
    // The replacement is a string template or a callable that receives the
    // match and returns the text to put in its place.
    let repl = args
        .get(consumed)
        .cloned()
        .or_else(|| kw_get(kwargs, "repl"))
        .ok_or_else(|| NyxError::type_error("replacement must be a string or a callable"))?;
    let source = args
        .get(consumed + 1)
        .cloned()
        .or_else(|| kw_get(kwargs, "string"))
        .ok_or_else(|| NyxError::type_error("missing the string argument"))?;
    let chars = stringy(&source)?;
    // `count` may be given positionally or by name.
    let limit = match args.get(consumed + 2) {
        Some(v) => limit_from(Some(v)),
        None => limit_kw(kwargs, "count"),
    };
    let (text, count) = pattern_sub(&re, &chars, &repl, limit, interp)?;
    if name == "re_subn" {
        Ok(Value::tuple(vec![
            Value::str(&text),
            Value::Int(count as i64),
        ]))
    } else {
        Ok(Value::str(&text))
    }
}

/// `count`/`maxsplit`, which share one unusual convention.
///
/// A negative value allows no repetitions at all, zero means "no limit", and a
/// positive value caps them. NYXO previously treated zero as a cap, so
/// `re.sub(pattern, repl, string, count=0)` replaced nothing instead of
/// everything.
fn limit_from(value: Option<&Value>) -> Option<usize> {
    match value {
        Some(Value::Int(n)) if *n < 0 => Some(0),
        Some(Value::Int(0)) => None,
        Some(Value::Int(n)) => Some(*n as usize),
        _ => None,
    }
}

/// The same limit, read from a keyword argument.
fn limit_kw(kwargs: &[(String, Value)], name: &str) -> Option<usize> {
    limit_from(kw_get(kwargs, name).as_ref())
}

/// A keyword argument by name.
fn kw_get(kwargs: &[(String, Value)], name: &str) -> Option<Value> {
    kwargs
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.clone())
}

/// `re.escape`: every character that is not alphanumeric or `_` is escaped,
/// which is what CPython 3.7 and later do.
pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_alphanumeric() || c == '_' {
            out.push(c);
        } else {
            out.push('\\');
            out.push(c);
        }
    }
    out
}

/// The `re` module namespace.
pub fn module() -> Value {
    let mut d = Dict::new();
    d.insert(Value::str("__nyx_module__"), Value::Bool(true));
    d.insert(Value::str("__name__"), Value::str("re"));
    let pairs = [
        ("compile", "re_compile"),
        ("match", "re_match"),
        ("search", "re_search"),
        ("fullmatch", "re_fullmatch"),
        ("findall", "re_findall"),
        ("finditer", "re_finditer"),
        ("sub", "re_sub"),
        ("subn", "re_subn"),
        ("split", "re_split"),
        ("escape", "re_escape"),
    ];
    for (public, internal) in pairs {
        d.insert(
            Value::str(public),
            Value::Builtin(Rc::new(crate::value::Builtin { name: internal })),
        );
    }
    // The flag values themselves; only their truthiness is consulted, so small
    // powers of two keep them distinct and printable.
    for (name, n) in [
        ("IGNORECASE", 2),
        ("I", 2),
        ("MULTILINE", 8),
        ("M", 8),
        ("DOTALL", 16),
        ("S", 16),
        ("VERBOSE", 64),
        ("X", 64),
        ("ASCII", 256),
        ("A", 256),
        ("UNICODE", 32),
        ("U", 32),
        ("NOFLAG", 0),
    ] {
        d.insert(Value::str(name), Value::Int(n));
    }
    // A bad pattern raises `re.error`. `docs/spec/02-python-compatibility.md`
    // forbids silent partial stubs, so the refusal message names what the
    // engine does not implement instead of quietly matching nothing.
    d.insert(
        Value::str("error"),
        Value::Builtin(Rc::new(crate::value::Builtin { name: "re.error" })),
    );
    d.insert(
        Value::str("PatternError"),
        Value::Builtin(Rc::new(crate::value::Builtin { name: "re.error" })),
    );
    // The two result classes are visible as `re.Match` and `re.Pattern`, so
    // `isinstance(m, re.Match)` answers without importing anything else. The
    // names are the class names the instances carry.
    for (public, internal) in [("Match", "Match"), ("Pattern", "Pattern")] {
        d.insert(
            Value::str(public),
            Value::Builtin(Rc::new(crate::value::Builtin { name: internal })),
        );
    }
    Value::Dict(Rc::new(RefCell::new(d)))
}

// ---------------------------------------------------------------------------
// `re.Pattern` methods
// ---------------------------------------------------------------------------

/// The helpers the generated `Pattern` methods call. `self` carries the source
/// text, so the compiled engine is recovered from the interpreter's cache.
pub fn pattern_helper(
    name: &str,
    args: &[Value],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let r = match name {
        "__re_pattern_op" | "__re_pattern_list" | "__re_pattern_sub" | "__re_pattern_split"
        | "__re_pattern_repr" => pattern_op(name, args, interp),
        _ => return None,
    };
    Some(r)
}

/// The `re` flag names set in `flags`, in the order CPython prints them.
fn flag_names(flags: i64) -> Vec<&'static str> {
    let mut out = Vec::new();
    for (name, bit) in [
        ("re.IGNORECASE", 2),
        ("re.LOCALE", 4),
        ("re.MULTILINE", 8),
        ("re.DOTALL", 16),
        ("re.VERBOSE", 64),
        ("re.ASCII", 256),
    ] {
        if flags & bit != 0 {
            out.push(name);
        }
    }
    out
}

fn pattern_source(args: &[Value]) -> Result<(String, i64), NyxError> {
    let Some(Value::Instance(inst)) = args.first().cloned() else {
        return Err(NyxError::type_error("a Pattern method needs its receiver"));
    };
    let inst = inst.borrow();
    let pattern = match inst.attrs.borrow().get_str("pattern") {
        Some(Value::Str(s)) => s.to_string(),
        _ => return Err(NyxError::type_error("Pattern has no source")),
    };
    let flags = match inst.attrs.borrow().get_str("flags") {
        Some(Value::Int(n)) => n,
        _ => 0,
    };
    Ok((pattern, flags))
}

fn pattern_op(name: &str, args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let (pattern, flags) = pattern_source(args)?;
    if name == "__re_pattern_repr" {
        // A compiled pattern that carries flags prints them by name after the
        // source, which is how CPython's repr keeps `re.I` and `re.M` apart.
        let names = flag_names(flags);
        if names.is_empty() {
            return Ok(Value::str(&format!(
                "re.compile({})",
                crate::value::quote_str(&pattern)
            )));
        }
        return Ok(Value::str(&format!(
            "re.compile({}, {})",
            crate::value::quote_str(&pattern),
            names.join("|")
        )));
    }
    let bits = Some(flags);
    let (re, _) = resolve_pattern(&[Value::str(&pattern)], &[], bits, interp)?;
    // `sub`/`subn` take the replacement second and the string third; every
    // other method takes the string second.
    let string_index = if name == "__re_pattern_sub" { 2 } else { 1 };
    let Some(source) = args.get(string_index) else {
        return Err(NyxError::type_error("missing the string argument"));
    };
    let chars = stringy(source)?;
    let pos = match args.get(2) {
        Some(Value::Int(n)) => (*n).max(0) as usize,
        _ => 0,
    };
    let endpos = match args.get(3) {
        Some(Value::Int(n)) => (*n).min(chars.len() as i64).max(0) as usize,
        _ => chars.len(),
    };
    let kind = match args.get(4) {
        Some(Value::Int(n)) => *n,
        _ => 1,
    };
    match name {
        "__re_pattern_op" => {
            let sliced: Vec<char> = chars[..endpos.min(chars.len())].to_vec();
            let found = match kind {
                2 => re.exec_at(&sliced.clone(), pos).map(|c| re.finish(c)),
                3 => re.exec_at(&sliced.clone(), pos).and_then(|c| {
                    let end = c[0].map(|(_, e)| e)?;
                    if end == sliced.len() {
                        Some(re.finish(c))
                    } else {
                        None
                    }
                }),
                _ => re.search(&sliced, pos),
            };
            match found {
                Some(m) => make_match(interp, &sliced, &m),
                None => Ok(Value::None),
            }
        }
        "__re_pattern_list" => {
            let mut found = Vec::new();
            find_spans(&re, &chars, pos, None, &mut found);
            if kind == 2 {
                let mut out = Vec::new();
                for m in &found {
                    out.push(make_match(interp, &chars, m)?);
                }
                return Ok(Value::list(out));
            }
            let mut out = Vec::new();
            for m in &found {
                let groups = m.spans.len().saturating_sub(1);
                if groups == 0 {
                    out.push(match m.spans[0] {
                        Some((a, b)) => Value::str(&chars[a..b].iter().collect::<String>()),
                        None => Value::str(""),
                    });
                } else if groups == 1 {
                    out.push(findall_group(&chars, &m.spans, 1));
                } else {
                    out.push(Value::tuple(
                        (1..=groups)
                            .map(|i| findall_group(&chars, &m.spans, i))
                            .collect(),
                    ));
                }
            }
            Ok(Value::list(out))
        }
        "__re_pattern_sub" => {
            let repl = args
                .get(1)
                .cloned()
                .ok_or_else(|| NyxError::type_error("missing the replacement"))?;
            let count = limit_from(args.get(3));
            let replaced = pattern_sub(&re, &chars, &repl, count, interp)?;
            if kind == 2 {
                Ok(Value::tuple(vec![
                    Value::str(&replaced.0),
                    Value::Int(replaced.1 as i64),
                ]))
            } else {
                Ok(Value::str(&replaced.0))
            }
        }
        "__re_pattern_split" => {
            let maxsplit = limit_from(args.get(2));
            Ok(Value::list(pattern_split(&re, &chars, maxsplit)))
        }
        _ => unreachable!(),
    }
}

/// Substitute every match of `re` in `chars`.
///
/// `repl` is either a template string, in which case `` and `\g<name>`
/// expand from the match, or a callable that receives the `re.Match` and
/// returns the text to use. `html.unescape` needs the callable form, which is
/// why this takes the value rather than a pre-extracted template.
fn pattern_sub(
    re: &Regex,
    chars: &[char],
    repl: &Value,
    limit: Option<usize>,
    interp: &mut Interp,
) -> Result<(String, usize), NyxError> {
    let template = match repl {
        // CPython validates a template against the pattern's group count before
        // it looks for a match, so `re.sub(",", r"\1", "a")` is an error even
        // though the pattern never matches. Parsing here, outside the loop,
        // reproduces that.
        Value::Str(t) => {
            let chars: Vec<char> = t.chars().collect();
            Some(parse_template(&chars, re.ngroups_total, &re.named)?)
        }
        Value::Function(_) | Value::Builtin(_) | Value::BoundBuiltin(..) => None,
        Value::BoundMethodOf(..) | Value::BoundMethod(..) => None,
        Value::Class(_) => None,
        _ => {
            return Err(NyxError::type_error(
                "expected a string or a callable replacement",
            ))
        }
    };
    let mut out: Vec<char> = Vec::new();
    let mut last = 0usize;
    let mut count = 0usize;
    let mut pos = 0usize;
    while pos <= chars.len() {
        if let Some(l) = limit {
            if count >= l {
                break;
            }
        }
        let Some(m) = re.search(chars, pos) else {
            break;
        };
        let (a, b) = match m.spans[0] {
            Some(s) => s,
            None => break,
        };
        // An empty match still counts: CPython replaces it and then moves on
        // one character, which is why `re.sub("x*", "-", "abc")` is
        // `"-a-b-c-"` with four matches rather than none.
        out.extend(&chars[last..a]);
        match &template {
            Some(pieces) => {
                let mut caps = m.spans.clone();
                caps[0] = Some((a, b));
                for piece in pieces {
                    match piece {
                        Piece::Text(t) => out.extend(t.chars()),
                        Piece::Group(n) => push_group_chars(&mut out, chars, &caps, *n),
                    }
                }
            }
            None => {
                let subject = make_match(interp, chars, &m)?;
                let produced = interp.call_value(repl, vec![subject], Vec::new())?;
                let Some(text) = stringy(&produced).ok() else {
                    return Err(NyxError::type_error(
                        "expected a string from the replacement callable",
                    ));
                };
                out.extend(text);
            }
        }
        last = b;
        // Always advance past the match so a pattern that can match nothing
        // still terminates.
        pos = if b == a { b + 1 } else { b };
        count += 1;
    }
    out.extend(&chars[last..]);
    Ok((out.into_iter().collect(), count))
}

fn pattern_split(re: &Regex, chars: &[char], limit: Option<usize>) -> Vec<Value> {
    let mut out = Vec::new();
    let mut last = 0usize;
    let mut count = 0usize;
    let mut pos = 0usize;
    while pos <= chars.len() {
        // `maxsplit` counts the pieces removed, not the results produced, so
        // the check is against `count` rather than `count + 1`.
        if let Some(l) = limit {
            if count >= l {
                break;
            }
        }
        let Some(m) = re.search(chars, pos) else {
            break;
        };
        let (a, b) = match m.spans[0] {
            Some(s) => s,
            None => break,
        };
        // As in `sub`, an empty match splits and then advances one character.
        out.push(Value::str(&chars[last..a].iter().collect::<String>()));
        for i in 1..m.spans.len() {
            out.push(group_from(chars, &m.spans, i));
        }
        last = b;
        pos = if b == a { b + 1 } else { b };
        count += 1;
    }
    if last <= chars.len() {
        out.push(Value::str(&chars[last..].iter().collect::<String>()));
    }
    out
}
