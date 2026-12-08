#!/usr/bin/env python3
"""Phase 0 documentation validator.

Checks relative Markdown links and anchors, YAML syntax, EBNF production
integrity, heading numbering, version mentions, and obvious Markdown table
inconsistencies.
Requires Python 3.11+ and PyYAML (for YAML files).
"""

from __future__ import annotations

import re
import sys
import urllib.parse
from collections import Counter
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None


ROOT = Path(__file__).resolve().parent.parent
MD_FILES = sorted(ROOT.rglob("*.md"))
LINK_RE = re.compile(r"!?\[([^\]]*)\]\(([^)]+)\)")
EXPLICIT_ANCHOR_RE = re.compile(r"<a\s+(?:id|name)=[\"']([^\"']+)[\"']", re.I)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
HEADING_NUM_RE = re.compile(r"^##\s+(\d+)\.\s+")


def slugify(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    text = re.sub(r"\s", "-", text.strip())
    return text


def anchors_for(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    anchors = set(EXPLICIT_ANCHOR_RE.findall(text))
    counts: Counter[str] = Counter()
    for line in text.splitlines():
        m = HEADING_RE.match(line)
        if not m:
            continue
        base = slugify(m.group(2))
        if not base:
            continue
        n = counts[base]
        anchors.add(base if n == 0 else f"{base}-{n}")
        counts[base] += 1
    return anchors


def split_target(raw: str) -> tuple[str, str]:
    raw = raw.strip()
    if raw.startswith("<") and ">" in raw:
        raw = raw[1 : raw.index(">")]
    if " " in raw:
        raw = raw.split(" ", 1)[0]
    parts = raw.split("#", 1)
    path = urllib.parse.unquote(parts[0])
    anchor = urllib.parse.unquote(parts[1]) if len(parts) == 2 else ""
    return path, anchor


def check_links() -> list[str]:
    errors: list[str] = []
    checked = 0
    for md in MD_FILES:
        text = md.read_text(encoding="utf-8")
        for m in LINK_RE.finditer(text):
            raw = m.group(2).strip()
            if raw.startswith(("http://", "https://", "mailto:", "tel:")):
                continue
            if raw.startswith("#"):
                path = md
                anchor = urllib.parse.unquote(raw[1:])
            else:
                rel, anchor = split_target(raw)
                if not rel:
                    path = md
                else:
                    path = (md.parent / rel).resolve()
            checked += 1
            line_no = text.count("\n", 0, m.start()) + 1
            if not path.exists():
                errors.append(f"{md.relative_to(ROOT)}:{line_no}: missing file {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
                continue
            if anchor and path.suffix.lower() == ".md":
                anchors = anchors_for(path)
                if anchor not in anchors:
                    errors.append(f"{md.relative_to(ROOT)}:{line_no}: missing anchor #{anchor} in {path.relative_to(ROOT)}")
    print(f"Links checked: {checked}")
    return errors


def check_yaml() -> list[str]:
    errors: list[str] = []
    if yaml is None:
        return ["PyYAML is not installed; cannot validate YAML files"]
    files = sorted(ROOT.rglob("*.yaml")) + sorted(ROOT.rglob("*.yml"))
    for path in files:
        try:
            yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{path.relative_to(ROOT)}: {exc}")
        else:
            print(f"YAML OK: {path.relative_to(ROOT)}")
    return errors


def check_heading_numbers() -> list[str]:
    warnings: list[str] = []
    for md in MD_FILES:
        nums: list[int] = []
        for line in md.read_text(encoding="utf-8").splitlines():
            m = HEADING_NUM_RE.match(line)
            if m:
                nums.append(int(m.group(1)))
        if len(nums) < 2:
            continue
        expected = list(range(1, len(nums) + 1))
        if nums != expected:
            warnings.append(f"{md.relative_to(ROOT)}: numbered headings are {nums}, expected {expected}")
    return warnings


def check_versions() -> list[str]:
    warnings: list[str] = []
    for md in MD_FILES:
        for i, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
            for m in re.finditer(r"(?:CPython|Python)\s+(3\.1[234])", line):
                version = m.group(1)
                if version != "3.13" and "sidecar" not in line.lower() and "3.12" not in line:
                    warnings.append(f"{md.relative_to(ROOT)}:{i}: mentions Python {version} without sidecar context: {line.strip()[:140]}")
    return warnings


def check_tables() -> list[str]:
    warnings: list[str] = []
    for md in MD_FILES:
        lines = md.read_text(encoding="utf-8").splitlines()
        i = 0
        while i < len(lines) - 1:
            if lines[i].lstrip().startswith("|") and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
                width = len(re.findall(r"(?<!\\)\|", lines[i]))
                j = i + 2
                while j < len(lines) and lines[j].lstrip().startswith("|"):
                    row_width = len(re.findall(r"(?<!\\)\|", lines[j]))
                    if row_width != width:
                        warnings.append(f"{md.relative_to(ROOT)}:{j + 1}: table row has {row_width} pipes, header has {width}")
                    j += 1
                i = j
            else:
                i += 1
    return warnings


EBNF_RE = re.compile(r"^([a-z_][a-z0-9_]*)\s*::=\s*", re.M)
EBNF_EXTERNAL = {
    "funcdef", "classdef", "async_funcdef", "decorators", "decorator",
    "if_stmt", "while_stmt", "for_stmt", "try_stmt", "with_stmt",
    "match_stmt", "assignment", "expression_stmt", "expression",
    "named_expression", "call", "primary", "atom", "trailer",
}


def check_ebnf() -> list[str]:
    path = ROOT / "docs" / "spec" / "grammar-extensions.ebnf"
    if not path.exists():
        return [f"missing {path.relative_to(ROOT)}"]
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"\(\*.*?\*\)", "", text, flags=re.S)
    errors: list[str] = []
    defs: dict[str, str] = {}
    matches = list(EBNF_RE.finditer(text))
    for i, m in enumerate(matches):
        name = m.group(1)
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        rhs = text[m.end():end].strip()
        if name in defs:
            errors.append(f"{path.name}: duplicate production {name}")
        defs[name] = rhs
    roots = {"train_stmt", "capability_expr", "async_directive_def", "decorated"}
    for name, rhs in defs.items():
        bare = re.sub(r"'[^']*'", "", rhs)
        refs = set(re.findall(r"\b[a-z_][a-z0-9_]*\b", bare))
        unknown = refs - set(defs) - EBNF_EXTERNAL
        if unknown:
            errors.append(f"{path.name}: {name} references undefined nonterminals: {sorted(unknown)}")
    for name in defs:
        if name not in roots and not any(re.search(rf"\b{re.escape(name)}\b", rhs) for rhs in defs.values()):
            errors.append(f"{path.name}: production {name} is defined but never referenced")
    if not defs:
        errors.append(f"{path.name}: no productions found")
    else:
        print(f"EBNF OK: {len(defs)} productions, {len(roots)} integration roots")
    return errors




def check_traceability() -> list[str]:
    if yaml is None:
        return ["PyYAML is not installed; cannot validate traceability"]
    path = ROOT / "docs" / "spec" / "requirements-traceability.yaml"
    if not path.exists():
        return [f"missing {path.relative_to(ROOT)}"]
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    allowed = {"specified", "in_progress", "implemented", "verified", "waived", "deferred"}
    requirements = data.get("requirements", [])
    if not requirements:
        errors.append("traceability: no requirements")
    ids: set[str] = set()
    for req in requirements:
        rid = req.get("id", "<missing>")
        if rid in ids:
            errors.append(f"traceability: duplicate requirement id {rid}")
        ids.add(rid)
        for key in ("title", "source", "priority", "spec", "delivery_phases", "verification", "status"):
            if key not in req:
                errors.append(f"traceability: {rid} missing {key}")
        if req.get("status") not in allowed:
            errors.append(f"traceability: {rid} has invalid status {req.get('status')}")
        for entry in req.get("spec", []):
            spec_file = ROOT / entry.get("file", "")
            if not spec_file.exists():
                errors.append(f"traceability: {rid} references missing {entry.get('file')}")
        for phase in req.get("delivery_phases", []):
            if not isinstance(phase, int) or phase < 0 or phase > 10:
                errors.append(f"traceability: {rid} has invalid phase {phase}")
        if not req.get("verification"):
            errors.append(f"traceability: {rid} has no verification method")
    gates = data.get("phase_gates", [])
    if [g.get("phase") for g in gates] != list(range(11)):
        errors.append(f"traceability: phase gates are {[g.get('phase') for g in gates]}, expected 0..10")
    artifacts = data.get("phase0_artifacts", [])
    artifact_ids: set[str] = set()
    for art in artifacts:
        aid = art.get("id", "<missing>")
        if aid in artifact_ids:
            errors.append(f"traceability: duplicate artifact id {aid}")
        artifact_ids.add(aid)
        if art.get("status") != "pending" and not (ROOT / art.get("artifact", "")).exists():
            errors.append(f"traceability: {aid} references missing {art.get('artifact')}")
    if errors:
        return errors
    print(f"Traceability OK: {len(requirements)} requirements, {len(artifacts)} artifacts, {len(gates)} gates")
    return []


def main() -> int:
    link_errors = check_links()
    yaml_errors = check_yaml()
    ebnf_errors = check_ebnf()
    trace_errors = check_traceability()
    heading_warnings = check_heading_numbers()
    version_warnings = check_versions()
    table_warnings = check_tables()

    print(f"Markdown files: {len(MD_FILES)}")
    print(f"Broken links/anchors: {len(link_errors)}")
    for item in link_errors:
        print(f"  ERROR {item}")
    print(f"YAML errors: {len(yaml_errors)}")
    for item in yaml_errors:
        print(f"  ERROR {item}")
    print(f"EBNF errors: {len(ebnf_errors)}")
    for item in ebnf_errors:
        print(f"  ERROR {item}")
    print(f"Traceability errors: {len(trace_errors)}")
    for item in trace_errors:
        print(f"  ERROR {item}")
    print(f"Heading numbering warnings: {len(heading_warnings)}")
    for item in heading_warnings:
        print(f"  WARN {item}")
    print(f"Version warnings: {len(version_warnings)}")
    for item in version_warnings:
        print(f"  WARN {item}")
    print(f"Table warnings: {len(table_warnings)}")
    for item in table_warnings:
        print(f"  WARN {item}")

    return 1 if link_errors or yaml_errors or ebnf_errors or trace_errors else 0


if __name__ == "__main__":
    sys.exit(main())
