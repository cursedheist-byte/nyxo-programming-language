#!/usr/bin/env python3
"""Compare two benchmark result sets and flag performance regressions.

Usage:
    python benchmarks/runner/compare_results.py BASE_LABEL NEW_LABEL
        [--langs nyxo,nyxo-base,python,cpp,rust,nyxo-aot]
        [--threshold 0.05] [--json OUT.json] [--md OUT.md]

BASE_LABEL and NEW_LABEL are directory names under `benchmarks/results/raw/`
(or paths to result directories).  Each must contain `inprocess_summary.json`
written by `bench_runner.py`.

For every suite the tool reports the median of the base and the new run, the
ratio (base / new, so greater than 1 means the new build is faster) and a
status.  A suite is a regression when the new median is more than
`--threshold` slower than the base median.  Checksum differences are always
errors.  The exit status is 1 when a checksum differs or a regression is
found, 0 otherwise, so the script can run in CI or after every optimisation
commit.

This is the regression-analysis step of the performance workflow (see
`benchmarks/README.md`).
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "benchmarks" / "results" / "raw"
DEFAULT_LANGS = ("nyxo",)


def resolve(label: str) -> Path:
    p = Path(label)
    if p.is_dir():
        return p
    return RAW_DIR / label


def load_summary(directory: Path, filename: str = "inprocess_summary.json"):
    path = directory / filename
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        # inprocess_summary.json is a list of rows; startup_summary.json is too.
        return {(r["suite"] if "suite" in r else r["program"], r["language"]): r for r in data}
    return data


def geomean(values):
    values = [v for v in values if v > 0]
    if not values:
        return float("nan")
    return math.exp(sum(math.log(v) for v in values) / len(values))


def compare(base_dir: Path, new_dir: Path, langs, threshold: float):
    base = load_summary(base_dir)
    new = load_summary(new_dir)
    if base is None or new is None:
        raise SystemExit(
            f"missing inprocess_summary.json in {base_dir if base is None else new_dir}"
        )
    suites = sorted({s for (s, _l) in base} | {s for (s, _l) in new})
    rows = []
    regressions = 0
    mismatches = 0
    for suite in suites:
        for lang in langs:
            b = base.get((suite, lang))
            n = new.get((suite, lang))
            if b is None or n is None:
                if b is not None or n is not None:
                    rows.append({
                        "suite": suite, "language": lang,
                        "base_ms": b["median_ms"] if b else None,
                        "new_ms": n["median_ms"] if n else None,
                        "ratio": None, "delta_pct": None,
                        "status": "only-base" if n is None else "only-new",
                        "checksum_ok": True,
                    })
                continue
            ratio = b["median_ns"] / n["median_ns"] if n["median_ns"] else float("nan")
            delta = (n["median_ns"] - b["median_ns"]) / b["median_ns"] * 100 if b["median_ns"] else 0.0
            checksum_ok = b["checksum"] == n["checksum"]
            if not checksum_ok:
                mismatches += 1
                status = "CHECKSUM"
            elif delta > threshold * 100:
                regressions += 1
                status = "REGRESSION"
            elif delta < -threshold * 100:
                status = "faster"
            else:
                status = "same"
            rows.append({
                "suite": suite, "language": lang,
                "base_ms": b["median_ms"], "new_ms": n["median_ms"],
                "ratio": ratio, "delta_pct": delta, "status": status,
                "checksum_ok": checksum_ok,
                "base_checksum": b["checksum"], "new_checksum": n["checksum"],
            })
    # Startup programs, if both sets measured them.
    startup_rows = []
    sb = load_summary(base_dir, "startup_summary.json")
    sn = load_summary(new_dir, "startup_summary.json")
    if sb and sn:
        for program in sorted({p for (p, _l) in sb} | {p for (p, _l) in sn}):
            for lang in langs + (["nyxo-base"] if "nyxo-base" not in langs else []):
                b = sb.get((program, lang))
                n = sn.get((program, lang))
                if b is None or n is None:
                    continue
                ratio = b["median_ns"] / n["median_ns"] if n["median_ns"] else float("nan")
                delta = (n["median_ns"] - b["median_ns"]) / b["median_ns"] * 100 if b["median_ns"] else 0.0
                status = "REGRESSION" if delta > threshold * 100 else ("faster" if delta < -threshold * 100 else "same")
                if status == "REGRESSION":
                    regressions += 1
                startup_rows.append({
                    "program": program, "language": lang,
                    "base_ms": b["median_ms"], "new_ms": n["median_ms"],
                    "ratio": ratio, "delta_pct": delta, "status": status,
                })
    ratios = [r["ratio"] for r in rows if r["ratio"] is not None and r["checksum_ok"]]
    summary = {
        "base": str(base_dir), "new": str(new_dir),
        "threshold": threshold, "langs": list(langs),
        "geomean_ratio": geomean(ratios),
        "regressions": regressions, "checksum_mismatches": mismatches,
        "rows": rows, "startup_rows": startup_rows,
    }
    return summary


def to_markdown(summary) -> str:
    out = []
    out.append(f"### Regression comparison: `{summary['new']}` vs `{summary['base']}`\n")
    out.append(
        f"Threshold: {summary['threshold'] * 100:.1f}% | "
        f"geomean speedup (base/new): **{summary['geomean_ratio']:.3f}x** | "
        f"regressions: {summary['regressions']} | checksum mismatches: {summary['checksum_mismatches']}\n"
    )
    out.append("| Suite | Language | Base median (ms) | New median (ms) | Base/New | Delta | Status |")
    out.append("|---|---|---:|---:|---:|---:|---|")
    for r in summary["rows"]:
        if r["base_ms"] is None or r["new_ms"] is None:
            out.append(f"| {r['suite']} | {r['language']} | {r['base_ms']} | {r['new_ms']} | - | - | {r['status']} |")
            continue
        out.append(
            f"| {r['suite']} | {r['language']} | {r['base_ms']:.3f} | {r['new_ms']:.3f} | "
            f"{r['ratio']:.3f}x | {r['delta_pct']:+.1f}% | {r['status']} |"
        )
    if summary["startup_rows"]:
        out.append("")
        out.append("| Startup | Language | Base median (ms) | New median (ms) | Base/New | Delta | Status |")
        out.append("|---|---|---:|---:|---:|---:|---|")
        for r in summary["startup_rows"]:
            out.append(
                f"| {r['program']} | {r['language']} | {r['base_ms']:.3f} | {r['new_ms']:.3f} | "
                f"{r['ratio']:.3f}x | {r['delta_pct']:+.1f}% | {r['status']} |"
            )
    out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--langs", default=",".join(DEFAULT_LANGS))
    ap.add_argument("--threshold", type=float, default=0.05,
                    help="fractional slowdown that counts as a regression (default 0.05 = 5%%)")
    ap.add_argument("--json", dest="json_out", default="")
    ap.add_argument("--md", dest="md_out", default="")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    summary = compare(resolve(args.base), resolve(args.new), langs, args.threshold)
    md = to_markdown(summary)
    if not args.quiet:
        print(md)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    bad = summary["regressions"] > 0 or summary["checksum_mismatches"] > 0
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
