#!/usr/bin/env python3
"""Build the NYXO static documentation website into ``website/``.

The pages are plain HTML generated from strings in this script plus the
frozen Protocol 5.0 / 6.0 JSON results and the recorded Mission 4 example
results, so numbers on the site cannot drift from the audited artifacts.
No external assets, fonts, scripts or trackers are used.

Usage (from the repository root):
    python website/tools/build_site.py
"""
from __future__ import annotations

import html
import json
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
REPO = SITE.parent
BASE = "https://cursedheist-byte.github.io/nyxo-programming-language/"
# Root-relative prefix for 404.html: GitHub Pages serves that file for unknown
# paths at any depth, so relative asset URLs would break there. Local previews
# should mirror the site under /nyxo-programming-language/.
ROOT = "/nyxo-programming-language/"
REPO_URL = "https://github.com/cursedheist-byte/nyxo-programming-language"
BUILD_DATE = "2026-12-29"
SITE_NAME = "NYXO Programming Language"

NAV = [
    ("index.html", "Overview"),
    ("docs.html", "Docs"),
    ("examples.html", "Examples"),
    ("benchmarks.html", "Benchmarks"),
    ("comparisons.html", "Comparisons &amp; limits"),
]

PAGE_META = {
    "index.html": (
        "NYXO: Python-compatible language and AI stack",
        "NYXO is a Python-compatible language with a Rust runtime, typed JIT/MASM AOT compiler and CPU-first AI stack: four-line training, agents, RAG and audited benchmarks.",
    ),
    "docs.html": (
        "Documentation: build, CLI and four-line AI",
        "Build NYXO, run the CLI, train a model in four lines, use checkpoints and the unified UIR compiler. Includes tested limits and exact commands.",
    ),
    "examples.html": (
        "Examples: language, compiler and AI programs",
        "Runnable NYXO examples: tiered JIT and MASM AOT, the four-line AI workflow with real parameter updates and checkpoints, and six recorded Mission 4 examples A-F.",
    ),
    "benchmarks.html": (
        "Benchmarks: audited Protocol 6.0, losses included",
        "Frozen Protocol 6.0 results for 25 compiler, runtime, tensor and training rows: 25/25 valid, 307/307 checks, 6 WIN / 12 LOSS / 6 TIE + 1 NYXO-ONLY, with disclosures.",
    ),
    "comparisons.html": (
        "Comparisons and honest limitations",
        "What NYXO compares against (manual CPython/NumPy, legacy vs UIR, language baselines), what is unavailable, and the GPU, training, UIR and deployment limits.",
    ),
}


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------
def esc(value) -> str:
    return html.escape(str(value), quote=True)


def code(text: str, label: str | None = None) -> str:
    label_html = f'<span class="code-label">{esc(label)}</span>' if label else ""
    return (
        f'<div class="code-block">{label_html}'
        f"<pre><code>{esc(text.strip())}</code></pre></div>"
    )


def badge(classification: str) -> str:
    cls = {
        "NYXO WIN": "win",
        "NYXO LOSS": "loss",
        "STATISTICAL TIE": "tie",
        "NYXO-ONLY": "only",
    }.get(classification, "neutral")
    return f'<span class="badge {cls}">{esc(classification)}</span>'


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "&mdash;"
    return f"{value:.{digits}f}"


def signed_pct(value: float) -> str:
    return f"{value:+.2f}%"


def load_json(rel: str):
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


M6 = load_json("benchmarks/ai/results/comparison_m6.json")
M5 = load_json("benchmarks/ai/results/comparison_m5.json")
M4 = load_json("examples/ai/mission4/results/examples_m4_results.json")
M6_ROWS = M6["results"]
M5_BY_ID = {r["id"]: r for r in M5["results"]}


def m6_by_id(row_id: str):
    for r in M6_ROWS:
        if r["id"] == row_id:
            return r
    raise KeyError(row_id)


def tier_table() -> str:
    order = ["runtime", "native", "end-to-end", "integrated"]
    rows = []
    for tier in order:
        t = M6["summary"]["by_tier"][tier]
        c = t["counts"]
        rows.append(
            "<tr>"
            f"<th scope=\"row\">{esc(tier)}</th>"
            f"<td class=\"num\">{t['rows']}</td>"
            f"<td class=\"num\">{t['n_matched_verified']}</td>"
            f"<td class=\"num\">{c['NYXO WIN']}</td>"
            f"<td class=\"num\">{c['NYXO LOSS']}</td>"
            f"<td class=\"num\">{c['STATISTICAL TIE']}</td>"
            f"<td class=\"num\">{c['NYXO-ONLY']}</td>"
            f"<td class=\"num\">{c['INVALID']}</td>"
            f"<td class=\"num\">{fmt(t['geomean_S_matched_verified'], 4)}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        "<thead><tr><th scope=\"col\">Tier</th><th scope=\"col\" class=\"num\">Rows</th>"
        "<th scope=\"col\" class=\"num\">Matched</th><th scope=\"col\" class=\"num\">WIN</th>"
        "<th scope=\"col\" class=\"num\">LOSS</th><th scope=\"col\" class=\"num\">TIE</th>"
        "<th scope=\"col\" class=\"num\">NYXO-ONLY</th><th scope=\"col\" class=\"num\">INVALID</th>"
        "<th scope=\"col\" class=\"num\">Geomean S (n)</th></tr></thead>"
        "<tbody>" + "\n".join(rows) + "</tbody></table></div>"
        '<p class="table-note">Protocol 6.0 tier summary from '
        "<code>benchmarks/ai/results/comparison_m6.json</code>. No cross-tier pooled score is produced. "
        "The two <code>integrated</code> WIN rows are <code>mlp_relu</code> rows hit by a Python reference timing anomaly "
        "(section 8 of the protocol); they are not cited as NYXO performance wins.</p>"
    )


def domain_table() -> str:
    order = [
        ("G_unified_compiler_runtime", "G &middot; unified compiler/runtime"),
        ("B_machine_learning_training", "B &middot; machine-learning training"),
        ("A_numerical_computing", "A &middot; numerical computing"),
    ]
    rows = []
    for key, label in order:
        d = M6["summary"]["by_domain"][key]
        c = d["counts"]
        rows.append(
            "<tr>"
            f"<th scope=\"row\">{label}</th>"
            f"<td class=\"num\">{d['rows']}</td>"
            f"<td class=\"num\">{c['NYXO WIN']}</td>"
            f"<td class=\"num\">{c['NYXO LOSS']}</td>"
            f"<td class=\"num\">{c['STATISTICAL TIE']}</td>"
            f"<td class=\"num\">{c['NYXO-ONLY']}</td>"
            f"<td class=\"num\">{fmt(d['geomean_S_matched_verified'], 4)}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        "<thead><tr><th scope=\"col\">Domain</th><th scope=\"col\" class=\"num\">Rows</th>"
        "<th scope=\"col\" class=\"num\">WIN</th><th scope=\"col\" class=\"num\">LOSS</th>"
        "<th scope=\"col\" class=\"num\">TIE</th><th scope=\"col\" class=\"num\">NYXO-ONLY</th>"
        "<th scope=\"col\" class=\"num\">Geomean S (matched)</th></tr></thead>"
        "<tbody>" + "\n".join(rows) + "</tbody></table></div>"
    )


def full_rows_table() -> str:
    rows = []
    for r in M6_ROWS:
        note = ""
        if "mlp_relu" in r["id"]:
            note = ' <abbr title="Python reference timing anomaly; not cited as a NYXO win">&#8224;</abbr>'
        rows.append(
            "<tr>"
            f"<td><code>{esc(r['id'])}</code>{note}</td>"
            f"<td>{badge(r['classification'])}</td>"
            f"<td class=\"num\">{fmt(r['T_NYXO_ms'], 4)}</td>"
            f"<td class=\"num\">{fmt(r['T_ref_ms'], 4)}</td>"
            f"<td class=\"num\">{fmt(r['S'], 4)}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        "<thead><tr><th scope=\"col\">Row</th><th scope=\"col\">Verdict</th>"
        "<th scope=\"col\" class=\"num\">T_NYXO (ms)</th><th scope=\"col\" class=\"num\">T_ref (ms)</th>"
        "<th scope=\"col\" class=\"num\">S</th></tr></thead>"
        "<tbody>" + "\n".join(rows) + "</tbody></table></div>"
        '<p class="table-note">S = median T_ref / median T_NYXO; S &gt; 1 favours NYXO. '
        "24 matched rows against the pinned manual CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34 reference plus "
        "1 standalone AOT row NYXO-ONLY. &#8224; Python reference anomaly: not counted as a NYXO win in prose.</p>"
    )


def m5_vs_m6_table() -> str:
    key_rows = [
        ("m5.uir.scalar.sum_loop.interpreter", "UIR scalar sum loop, interpreter"),
        ("m5.uir.bigint.factorial50.interpreter", "UIR BigInt factorial-50, interpreter"),
        ("m5.uir.tensor.elem_chain.unfused", "UIR F64 elementwise chain, unfused"),
        ("m5.uir.tensor.elem_chain.fused", "UIR F64 elementwise chain, fused"),
        ("m5.uir.scalar.sum_loop.jit", "UIR scalar sum loop, tiered JIT"),
        ("m5.uir.scalar.float_loop.jit", "UIR float loop, tiered JIT"),
        ("m5.uir.cross_domain.scalar_tensor_mix", "Cross-domain scalar+tensor mix"),
        ("m5.uir.scalar.sum_loop.aot", "Standalone MASM AOT, sum loop"),
        ("m5.train.linear_mse_step.b32x64_f32", "Linear+MSE+SGD training step (4,160 params)"),
        ("m5.aig_legacy.layernorm.64x256_f32", "AIG LayerNorm 64x256, legacy"),
        ("m5.aig_uir.layernorm.64x256_f32", "AIG LayerNorm 64x256, UIR"),
    ]
    rows = []
    for rid, label in key_rows:
        a = M5_BY_ID[rid]
        b = m6_by_id(rid)
        rows.append(
            "<tr>"
            f"<th scope=\"row\">{esc(label)}</th>"
            f"<td class=\"num\">{fmt(a['T_NYXO_ms'], 4)}</td>"
            f"<td class=\"num\">{fmt(a['T_ref_ms'], 4)}</td>"
            f"<td class=\"num\">{fmt(a['S'], 4)}</td>"
            f"<td class=\"num\">{fmt(b['T_NYXO_ms'], 4)}</td>"
            f"<td class=\"num\">{fmt(b['T_ref_ms'], 4)}</td>"
            f"<td class=\"num\">{fmt(b['S'], 4)}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        "<thead><tr><th scope=\"col\" rowspan=\"2\">Workload</th>"
        "<th scope=\"colgroup\" colspan=\"3\" style=\"text-align:center\">Protocol 5.0 (frozen)</th>"
        "<th scope=\"colgroup\" colspan=\"3\" style=\"text-align:center\">Protocol 6.0 (frozen)</th></tr>"
        "<tr><th scope=\"col\" class=\"num\">NYXO ms</th><th scope=\"col\" class=\"num\">Ref ms</th>"
        "<th scope=\"col\" class=\"num\">S</th><th scope=\"col\" class=\"num\">NYXO ms</th>"
        "<th scope=\"col\" class=\"num\">Ref ms</th><th scope=\"col\" class=\"num\">S</th></tr></thead>"
        "<tbody>" + "\n".join(rows) + "</tbody></table></div>"
    )


def pairs_table() -> str:
    rows = []
    for p in M6["summary"]["pairs"]:
        direction = "faster" if p["candidate_time_delta_percent"] < 0 else "slower"
        rows.append(
            "<tr>"
            f"<td><code>{esc(p['pair_id'])}</code></td>"
            f"<td class=\"num\">{fmt(p['baseline_median_ms'], 4)}</td>"
            f"<td class=\"num\">{fmt(p['candidate_median_ms'], 4)}</td>"
            f"<td class=\"num\">{signed_pct(p['candidate_time_delta_percent'])} ({direction})</td>"
            f"<td class=\"num\">{fmt(p.get('candidate_vs_baseline_mann_whitney_p'), 4)}</td>"
            f"<td>{'yes' if p.get('fingerprints_bit_identical') else 'NO'}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        "<thead><tr><th scope=\"col\">Pair (baseline &rarr; candidate)</th>"
        "<th scope=\"col\" class=\"num\">Baseline ms</th><th scope=\"col\" class=\"num\">Candidate ms</th>"
        "<th scope=\"col\" class=\"num\">Candidate time delta</th><th scope=\"col\" class=\"num\">MW p</th>"
        "<th scope=\"col\">Fingerprints identical</th></tr></thead>"
        "<tbody>" + "\n".join(rows) + "</tbody></table></div>"
        '<p class="table-note">Supplementary NYXO-internal pairs: never counted as WIN/LOSS or matched verdicts. '
        "<code>elem_chain</code> compares unfused &rarr; fused; the other eight compare legacy AIG &rarr; UIR.</p>"
    )


def examples_table() -> str:
    rows = []
    for e in M4["examples"]:
        ok = "yes" if e.get("ok") else "NO"
        rows.append(
            "<tr>"
            f"<td><strong>{esc(e['example'])}</strong></td>"
            f"<td><code>{esc(e['file'])}</code></td>"
            f"<td>{esc(e['description'])}</td>"
            f"<td class=\"num\">{e['seconds']:.3f}</td>"
            f"<td class=\"num\">{e['returncode']}</td>"
            f"<td>{ok}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        "<thead><tr><th scope=\"col\">#</th><th scope=\"col\">File</th><th scope=\"col\">What it does</th>"
        "<th scope=\"col\" class=\"num\">Seconds</th><th scope=\"col\" class=\"num\">Exit</th>"
        "<th scope=\"col\">OK flag</th></tr></thead>"
        "<tbody>" + "\n".join(rows) + "</tbody></table></div>"
        f'<p class="table-note">Refreshed release run: <code>{esc(M4["generated_utc"])}</code>, '
        f'<code>nyxo.exe</code> {M4["binary_bytes"]:,} B, recorded against commit '
        f'<code>{esc(M4["git_head"][:12])}</code>. Full stdout is in '
        "<code>examples/ai/mission4/results/EXAMPLES_M4_RESULTS.md</code>.</p>"
    )


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------
def page(
    filename: str,
    title: str,
    description: str,
    body: str,
    *,
    abs_links: bool = False,
    noindex: bool = False,
) -> str:
    is_index = filename == "index.html"
    canonical = BASE if is_index else BASE + filename
    prod_base = ROOT if abs_links else ""
    rel = (lambda target: prod_base + target)
    nav_items = []
    for target, label in NAV:
        current = ' aria-current="page"' if target == filename else ""
        nav_items.append(f'<li><a href="{rel(target)}"{current}>{label}</a></li>')
    nav_items.append(
        f'<li><a class="nav-ext" href="{REPO_URL}" rel="noopener">GitHub &#8599;</a></li>'
    )

    graph = [
        {
            "@type": "WebSite",
            "@id": BASE + "#website",
            "url": BASE,
            "name": SITE_NAME,
            "description": "Documentation, examples, audited benchmark results and limitations for NYXO 0.1.0.",
            "inLanguage": "en",
        },
        {
            "@type": "WebPage",
            "@id": canonical,
            "url": canonical,
            "name": title,
            "description": description,
            "isPartOf": {"@id": BASE + "#website"},
            "dateModified": BUILD_DATE,
            "inLanguage": "en",
        },
    ]
    if is_index:
        graph.append(
            {
                "@type": "SoftwareSourceCode",
                "name": "NYXO",
                "version": "0.1.0",
                "codeRepository": REPO_URL,
                "programmingLanguage": ["Rust", "Python"],
                "description": "Python-compatible language runtime, typed SSA compiler (UIR), x86-64 MASM AOT/JIT backends and a CPU-first AI stack with a four-line training workflow.",
            }
        )
    else:
        label = "Overview" if filename == "404.html" else title.split(":")[0]
        graph.append(
            {
                "@type": "BreadcrumbList",
                "itemListElement": [
                    {"@type": "ListItem", "position": 1, "name": "Overview", "item": BASE},
                    {"@type": "ListItem", "position": 2, "name": label, "item": canonical},
                ],
            }
        )
    jsonld = json.dumps({"@context": "https://schema.org", "@graph": graph}, ensure_ascii=True)
    jsonld = jsonld.replace("</", "<\\/")
    robots = "noindex,follow" if noindex else "index,follow,max-image-preview:large"
    local = (lambda target: prod_base + target)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<meta name="description" content="{esc(description)}">
<meta name="robots" content="{robots}">{'' if noindex else f'{chr(10)}<link rel="canonical" href="{canonical}">'}
<meta property="og:type" content="website">
<meta property="og:site_name" content="{SITE_NAME}">
<meta property="og:locale" content="en_US">
<meta property="og:title" content="{esc(title)}">
<meta property="og:description" content="{esc(description)}">
<meta property="og:url" content="{canonical}">
<meta property="og:image" content="{BASE}assets/og-card.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="NYXO - One typed compiler. A real CPU-first AI stack. Protocol 6.0: 25/25 rows valid.">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{esc(title)}">
<meta name="twitter:description" content="{esc(description)}">
<meta name="twitter:image" content="{BASE}assets/og-card.png">
<meta name="theme-color" content="#07111f">
<link rel="icon" href="{local('favicon.svg')}" type="image/svg+xml">
<link rel="manifest" href="{local('site.webmanifest')}">{'' if noindex else f'{chr(10)}<link rel="sitemap" type="application/xml" href="{local("sitemap.xml")}">'}
<link rel="stylesheet" href="{local('assets/style.css')}">
<script src="{local('assets/site.js')}" defer></script>
<script type="application/ld+json">{jsonld}</script>
</head>
<body>
<a class="skip-link" href="#main">Skip to content</a>
<header class="site-header">
  <div class="wrap header-row">
    <a class="brand" href="{rel('index.html')}" aria-label="NYXO home">
      <svg viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="8" fill="#2dd4bf"/><path d="M8.5 23.5V8.5l15 15v-15" fill="none" stroke="#04222b" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/></svg>
      <span>NYXO<small>0.1.0 &middot; Project Eternity</small></span>
    </a>
    <button class="nav-toggle" type="button" aria-expanded="false" aria-controls="site-nav">Menu</button>
    <nav class="site-nav" id="site-nav" aria-label="Primary">
      <ul>
        {''.join(nav_items)}
      </ul>
    </nav>
  </div>
</header>
<main id="main">
{body}
</main>
<footer class="site-footer">
  <div class="wrap">
    <div class="footer-grid">
      <div>
        <h2>NYXO 0.1.0</h2>
        <p class="small" style="color:#b6c8dc">A Python-compatible language runtime, unified typed-SSA compiler and CPU-first AI stack. Built in Rust; verified on one offline Windows x86-64 host.</p>
      </div>
      <div>
        <h2>Explore</h2>
        <ul class="footer-links">
          <li><a href="{rel('docs.html')}">Documentation</a></li>
          <li><a href="{rel('examples.html')}">Examples</a></li>
          <li><a href="{rel('benchmarks.html')}">Protocol 6.0 benchmarks</a></li>
          <li><a href="{rel('comparisons.html')}">Comparisons &amp; limits</a></li>
          <li><a href="{rel('sitemap.xml')}">Sitemap</a></li>
        </ul>
      </div>
      <div>
        <h2>Source &amp; evidence</h2>
        <ul class="footer-links">
          <li><a href="{REPO_URL}" rel="noopener">GitHub repository</a></li>
          <li><a href="{REPO_URL}/blob/main/benchmarks/ai/AI_BENCHMARK_PROTOCOL_6.md" rel="noopener">Protocol 6.0 document</a></li>
          <li><a href="{REPO_URL}/blob/main/docs/ai/STATUS.md" rel="noopener">AI status matrix</a></li>
          <li><a href="{REPO_URL}/blob/main/docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md" rel="noopener">Project Eternity final report</a></li>
        </ul>
      </div>
    </div>
    <div class="footer-bottom">
      Static site with no cookies, analytics, ads, sponsored links or external fonts. Numbers come from frozen, audited artifacts in the repository; read the limitations before quoting them. Licence unresolved &mdash; see the repository.
    </div>
  </div>
</footer>
</body>
</html>
"""


# --------------------------------------------------------------------------
# Shared content snippets
# --------------------------------------------------------------------------
FOUR_LINE = """import nyxo.ai as ai

model = ai.Sequential([ai.Dense(2, 16, seed=1), ai.GELU(), ai.Dense(16, 3, seed=2)])
model.compile(optimizer=ai.AdamW(lr=0.05), loss=ai.CrossEntropy(), metrics=["accuracy"])
data = ai.Dataset.from_csv("toy.csv", target="label", normalize=True)
history = model.fit(data, epochs=40, batch_size=4, verbose=False, seed=7)"""

FOUR_LINE_SHORT = """model = ai.Sequential([ai.Dense(2, 16, seed=1), ai.GELU(), ai.Dense(16, 3, seed=2)])
model.compile(optimizer=ai.AdamW(lr=0.05), loss=ai.CrossEntropy(), metrics=["accuracy"])
data = ai.Dataset.from_csv("toy.csv", target="label", normalize=True)
history = model.fit(data, epochs=40, batch_size=4, verbose=False, seed=7)"""

QUICKSTART = """# Windows x86_64 reference host, from the repository root
$env:CARGO_TARGET_DIR = 'E:/nyxo-target'
cargo build --release --offline -p nyxo_cli -j 1
E:/nyxo-target/x86_64-pc-windows-gnu/release/nyxo.exe run examples/hello.nyx
E:/nyxo-target/x86_64-pc-windows-gnu/release/nyxo.exe run examples/ai/mission4/a_classification.nyx"""


def stat_card(num: str, label: str) -> str:
    return f'<div class="stat"><span class="num">{num}</span><span class="lbl">{label}</span></div>'


# --------------------------------------------------------------------------
# index.html
# --------------------------------------------------------------------------
sum_jit = m6_by_id("m5.uir.scalar.sum_loop.jit")
float_jit = m6_by_id("m5.uir.scalar.float_loop.jit")

INDEX_BODY = f"""
<section class="hero">
  <div class="wrap hero-grid">
    <div>
      <p class="eyebrow">NYXO 0.1.0 &middot; Project Eternity</p>
      <h1>A Python-compatible language and AI stack that runs on your CPU.</h1>
      <p class="lead">NYXO pairs a Rust runtime and tiered execution (interpreter, bytecode VM, x86-64 JIT) with a unified typed-SSA compiler, a working x86-64 MASM AOT backend, and a CPU-first AI stack: tensors, autograd, neural networks, transformers, a four-line training workflow, agents, RAG, media tools and validated checkpoints.</p>
      <div class="hero-actions">
        <a class="btn btn-primary" href="docs.html">Read the documentation</a>
        <a class="btn btn-ghost" href="benchmarks.html">Protocol 6.0 results</a>
        <a class="btn btn-ghost" href="{REPO_URL}" rel="noopener">GitHub repository</a>
      </div>
      <div class="hero-facts">
        <span class="pill">25/25 audited benchmark rows valid</span>
        <span class="pill">307/307 row checks</span>
        <span class="pill">Four-line real training</span>
        <span class="pill">No GPU or DL-framework parity claims</span>
      </div>
    </div>
    <aside class="hero-panel" aria-label="Four-line training workflow">
      <h2>The four-line AI workflow</h2>
      <pre><code>{esc(FOUR_LINE_SHORT)}</code></pre>
      <p class="small" style="color:#b6c8dc;margin:0.8rem 0 0">The four statements really forward, backward and update parameters. Measured probe: 99 parameters, 4 of 4 parameter tensors changed, loss 1.110178 &rarr; 0.000506, checkpoint reload produced identical predictions. <a href="examples.html" style="color:#7dd3e8">See the evidence &rarr;</a></p>
    </aside>
  </div>
</section>

<section class="section tight" aria-label="Key protocol facts">
  <div class="wrap grid cols-4">
    {stat_card("25 / 25", "Protocol 6.0 rows valid (24 matched + 1 NYXO-ONLY); 307/307 row checks, audit_ok=true")}
    {stat_card("6 / 12 / 6", "Strict matched verdicts: WIN / LOSS / TIE. Two WINs are a disclosed Python MLP anomaly, not NYXO wins.")}
    {stat_card(f"{sum_jit['S']:.2f}x", f"UIR sum loop on the tiered JIT vs CPython: {sum_jit['T_NYXO_ms']:.3f} ms vs {sum_jit['T_ref_ms']:.3f} ms (S)")}
    {stat_card("1.6&times;", "Faster sum-loop interpreter in our own series (84.17 ms in Protocol 5.0 &rarr; 51.24 ms in Protocol 6.0; cross-campaign, still a loss to CPython)")}
  </div>
</section>

<section class="section" id="inside">
  <div class="wrap">
    <div class="section-head">
      <p class="kicker">What is inside</p>
      <h2>One workspace: language, compiler, AI runtime and evidence</h2>
      <p class="lead-sm">Twelve Rust crates under <code>crates/</code>, a Python-compatible front end including BigInt and classes, a typed SSA layer shared by the native pipeline and the AI graph engine, and a high-level <code>nyxo.ai</code> stdlib. Everything below is implemented in this repository and covered by tests; the edges are listed on the <a href="comparisons.html">comparisons &amp; limits</a> page.</p>
    </div>
    <div class="grid cols-3">
      <article class="card">
        <span class="icon">01</span>
        <h3>Language runtime &amp; tiers</h3>
        <p>Tree-walking interpreter (Tier 0), bytecode VM (Tier 1), integer specialization (Tier 2) and a native x86-64 JIT for hot pure-integer functions and loops (Tier 3, default). <code>nyxo run/profile/check</code> expose the tiers.</p>
      </article>
      <article class="card">
        <span class="icon">02</span>
        <h3>Unified compiler (UIR)</h3>
        <p>A typed SSA over scalars and tensors with a verifier, reference evaluator, interpreter, optimizer, cost-aware fusion, memory planning, a standalone MASM/COFF AOT backend and a tiered JIT with guards, deopt and a bounded cache.</p>
      </article>
      <article class="card">
        <span class="icon">03</span>
        <h3>Tensors, autograd, networks</h3>
        <p>F16/BF16/F32/F64/Int/Bool tensors on CPU, reverse-mode autograd, finite-difference gradcheck, Linear/Conv2d/RNN/LSTM, BatchNorm, LoRA, and a tiny GPT-style <code>CausalLM</code> with RoPE, GQA, SwiGLU and KV cache.</p>
      </article>
      <article class="card">
        <span class="icon">04</span>
        <h3>Four-line training workflow</h3>
        <p><code>Sequential</code>, <code>compile</code>, <code>Dataset</code>, <code>fit</code>: real optimizer steps, metrics, schedules, early stopping, LoRA, and checkpoint save/load with SHA-256 integrity checks.</p>
      </article>
      <article class="card">
        <span class="icon">05</span>
        <h3>Agents, RAG &amp; data</h3>
        <p>Mock/Echo/OpenAI-compatible providers, tool registry with budgets, sandboxing and redacted audit logs, workflows, memory, exact and HNSW-style vector indexes, retriever, CSV/JSON/JSONL loaders and a columnar table engine.</p>
      </article>
      <article class="card">
        <span class="icon">06</span>
        <h3>Interop, media &amp; tooling</h3>
        <p>Safetensors, GGUF Q8_0 subset, ONNX MLP subset, Hugging Face Llama-style config/state-dict subset, weight-only INT8/INT4 inference, PNG/BMP/PPM/WAV/FFT/log-mel tools, <code>nyxo doctor/deploy/verify</code> and a VS Code extension.</p>
      </article>
    </div>
  </div>
</section>

<section class="section alt" id="benchmarks-preview">
  <div class="wrap">
    <div class="section-head">
      <p class="kicker">Protocol 6.0</p>
      <h2>Measured, audited, and reported with the losses intact</h2>
      <p class="lead-sm">Protocol 6.0 re-measured the 25 compiler/runtime/tensor/training rows from frozen Protocol 5.0 after Project Eternity's optimizations, using fresh 4-block ABBA campaigns against the pinned manual CPython 3.14.7 / NumPy 2.5.2 reference. Strict rules: seeded bootstrap 95% CI for S plus Mann-Whitney U at &alpha; = 0.01; ties are never wins; NYXO-ONLY rows are neither wins nor losses.</p>
    </div>
    {tier_table()}
    <div class="grid cols-3 mt-2">
      <div class="callout ok mb-0" style="margin:0">
        <strong class="title">What improved</strong>
        <p>Fused F64 elementwise now beats unfused in the same campaign (&minus;27.75%) and <code>elem_chain</code> S rose from 0.1671 to 0.6930; the sum-loop interpreter time dropped from 84.17 ms to 51.24 ms.</p>
      </div>
      <div class="callout warn mb-0" style="margin:0">
        <strong class="title">What is still slower</strong>
        <p>Both <code>elem_chain</code> rows still lose to NumPy; the scalar/BigInt interpreters lose; 8 integrated AIG rows lose. The UIR path is faster on 3 of 9 internal pairs and slower on 6.</p>
      </div>
      <div class="callout warn mb-0" style="margin:0">
        <strong class="title">What is contaminated</strong>
        <p>The Python MLP reference produced 0.6&ndash;38.7 ms bimodal samples, handing two apparent NYXO wins to rows that lost in Protocol 5.0. We do not cite those as wins.</p>
      </div>
    </div>
    <p class="mt-2"><a href="benchmarks.html">Read all 25 rows and the audit &rarr;</a> &nbsp;&middot;&nbsp; <a href="comparisons.html">See comparisons and limits &rarr;</a></p>
  </div>
</section>

<section class="section">
  <div class="wrap two-col">
    <div>
      <p class="kicker">Start</p>
      <h2>Build and run from source</h2>
      <p>The reference environment is Windows 10 Pro x86_64 with the GNU Rust target, MASM <code>ml64</code>, GNU <code>ld</code> and the MinGW-w64 CRT. The workspace <code>.cargo/config.toml</code> redirects the target directory to <code>E:/nyxo-target</code>.</p>
      {code(QUICKSTART, "PowerShell")}
      <p class="small">Linux/macOS builds and other targets are not verified by this campaign. The frozen <code>release/nyxo.exe</code> is a historical 0.1.0 build without the AI features; use a freshly built binary.</p>
    </div>
    <div>
      <p class="kicker">Honest status</p>
      <h2>What we explicitly do not claim</h2>
      <ul class="clean-list">
        <li><strong>No CUDA or GPU training.</strong> CUDA is not compiled; the GeForce GT 730 (cc 2.1) is unusable for CUDA. OpenCL 1.1 exists for inference-only ops and an explicit f32 graph subset, not autograd, training, or UIR.</li>
        <li><strong>No PyTorch/TensorFlow/JAX parity claim.</strong> Those packages were unavailable offline; references are manual CPython/NumPy and (historically) ONNX Runtime.</li>
        <li><strong>No GPU benchmark headline.</strong> Protocol 6.0 has no GPU rows; earlier GPU rows were NYXO-ONLY kernel measurements.</li>
        <li><strong>No full Python parity.</strong> CPython syntax/object model are broadly supported within the documented subset; full stdlib coverage is not claimed.</li>
        <li><strong>No single cross-tier score.</strong> Tiers and domains are reported separately. Shared-host noise is disclosed in the protocol.</li>
      </ul>
      <p><a href="comparisons.html">Full limitations &rarr;</a></p>
    </div>
  </div>
</section>
"""

# --------------------------------------------------------------------------
# docs.html
# --------------------------------------------------------------------------
DOCS_BODY = f"""
<section class="hero compact">
  <div class="wrap">
    <p class="eyebrow">Documentation</p>
    <h1>What works today, how to run it, and where the edges are.</h1>
    <p class="lead">This page is a map of the repository: build commands, CLI surface, the four-line AI workflow, the unified compiler and the AI stack. Deep reference material lives in <code>docs/</code> on GitHub.</p>
  </div>
</section>

<section class="section">
  <div class="wrap">
    <nav class="toc" aria-label="On this page">
      <h2>On this page</h2>
      <ol>
        <li><a href="#build">Build and test</a></li>
        <li><a href="#cli">CLI commands</a></li>
        <li><a href="#fourline">Four-line AI workflow</a></li>
        <li><a href="#architecture">Architecture</a></li>
        <li><a href="#uir">Unified compiler and runtime</a></li>
        <li><a href="#ai-stack">AI engine and inference</a></li>
        <li><a href="#checkpoints">Checkpoints and formats</a></li>
        <li><a href="#agents-data">Agents, RAG, media and data</a></li>
        <li><a href="#docs-map">Documentation map</a></li>
      </ol>
    </nav>

    <h2 id="build">Build and test</h2>
    <p>Verified on the reference host with <code>rustc</code>/<code>cargo</code> 1.101.0, target <code>x86_64-pc-windows-gnu</code>, release profile <code>opt-level=3</code>, <code>lto="thin"</code>, <code>codegen-units=1</code>. All commands work offline with the vendored/cached registry.</p>
    {code('''$env:CARGO_TARGET_DIR = 'E:/nyxo-target'
cargo build --release --offline -p nyxo_cli -j 1
cargo build --release --offline -p nyx_ai_bench -j 1
cargo test --offline --workspace -j 1''', "PowerShell")}
    <div class="callout info">
      <strong class="title">Binaries verified for Project Eternity</strong>
      <p><code>nyxo.exe</code>: 20,386,398 B, SHA-256 <code>5b95b3d527b92aa38825ad5f2262845167f667f6783a37ae393dd42b5ba343ec</code>.<br>
      <code>nyx_ai_bench.exe</code>: 4,491,787 B, SHA-256 <code>8ad67a85fcda921ca1f0ba59c4340b7e4e152c4260f9bc8b2986570c184636a5</code>.</p>
    </div>
    <p class="small">The frozen <code>release/nyxo.exe</code> (14,569,919 B, SHA-256 <code>ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13</code>) is a preserved historical build without Mission 4/5 AI features; it was not modified.</p>

    <h2 id="cli">CLI commands</h2>
    <div class="table-wrap"><table>
      <thead><tr><th scope="col">Command</th><th scope="col">What it actually does</th></tr></thead>
      <tbody>
        <tr><td><code>nyxo run [--tier 0..3] &lt;file&gt;</code></td><td>Parse and execute a <code>.nyx</code>/<code>.py</code> file. Tier 0 interpreter, 1 bytecode VM, 2 VM + specialization, 3 + native JIT (default).</td></tr>
        <tr><td><code>nyxo profile [--json] &lt;file&gt;</code></td><td>Run and print tier/JIT profile stats on stderr; optional <code>--cache-limit N</code>.</td></tr>
        <tr><td><code>nyxo check &lt;file&gt;</code></td><td>Parse and report diagnostics. Not semantic or AI analysis.</td></tr>
        <tr><td><code>nyxo coverage &lt;file&gt; [--json]</code></td><td>Report whole-program legacy &rarr; UIR lowering, AOT backend choice and source coverage.</td></tr>
        <tr><td><code>nyxo strategy &lt;file&gt; [--override ...] [--run]</code></td><td>Show/execute the unified plan: <code>auto|interpreter|jit|tensor|gpu|aot</code>, <code>--hot N</code>, <code>--no-native</code>, <code>--json</code>. <code>gpu</code> records an honest CPU fallback because UIR is CPU-only.</td></tr>
        <tr><td><code>nyxo build --aot &lt;file&gt; -o PATH</code></td><td>Compile the scalar subset to a standalone executable with MASM/COFF (used when <code>NYXO_AOT_BACKEND=uir</code> or no C compiler is found).</td></tr>
        <tr><td><code>nyxo build &lt;path&gt;</code></td><td>Without <code>--aot</code>: check every <code>.nyx</code>/<code>.py</code> file; it does not emit a binary. / <code>nyxo fmt</code> is a parse-validating formatter that emits source unchanged.</td></tr>
        <tr><td><code>nyxo test &lt;dir&gt;</code></td><td>Run recorded corpus cases (<code>.expected</code>/<code>.error</code>).</td></tr>
        <tr><td><code>nyxo new &lt;dir&gt;</code></td><td>Scaffold <code>nyxo.json</code>, <code>main.nyx</code>, a passing test and README.</td></tr>
        <tr><td><code>nyxo doctor [path] [--json]</code></td><td>Report CPU/JIT/OpenCL/CUDA/AOT availability and validate a project or bundle.</td></tr>
        <tr><td><code>nyxo deploy &lt;path&gt; [-o DIR]</code> / <code>nyxo verify &lt;dir&gt;</code></td><td>Write a bundle with launchers and a SHA-256 manifest; verify sizes/hashes/unlisted files. Integrity only, no signing. <code>deploy --aot</code> fails explicitly without the native C backend.</td></tr>
        <tr><td><code>nyxo ai init|check|devices|doctor|benchmark|train|infer</code></td><td>AI workflow commands. <code>train</code>/<code>infer</code> execute files on tier 3; <code>ai check</code> is a front-end parse check.</td></tr>
        <tr><td><code>nyxo repl</code> / <code>nyxo version</code></td><td>Interactive read-eval loop (blank-line terminated blocks) and version string.</td></tr>
      </tbody>
    </table></div>

    <h2 id="fourline">The four-line AI workflow</h2>
    <p>After the import, four Python-style statements define, compile, load data for and train a real model. The run below is the exact probe executed with the rebuilt release binary; it is also available as example A in <code>examples/ai/mission4/</code>.</p>
    {code(FOUR_LINE, "four_line.nyx")}
    {code('''params: 99 tensors: 4 changed_tensors: 4
loss_first: 1.110178 loss_last: 0.000506 decreased: True
acc_first: 0.3333 acc_last: 1.0
param_w0: 0.347588 -> 0.538174
reload_preds_equal: True reload_loss_equal: True
preds: [1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0]
TRAIN_PROBE_OK''', "stdout (release nyxo.exe)")}
    <p>In a separate process, <code>ai.load_model("probe.nyxk")</code> produced the same predictions and probabilities summing to 1.0. Corrupting a payload byte was rejected with <code>checkpoint integrity check failed: optimizer sha256 ... does not match header ...</code>, corrupting the JSON header was rejected as a malformed checkpoint, and a missing path raised <code>cannot read ... (os error 2)</code>.</p>
    <div class="table-wrap"><table>
      <thead><tr><th scope="col">Pieces</th><th scope="col">API surface (all tested)</th></tr></thead>
      <tbody>
        <tr><td>Models</td><td><code>ai.Sequential</code>, <code>ai.Dense</code>, <code>ai.GELU</code>, <code>ai.ReLU</code>, <code>ai.Tanh</code>, <code>ai.Conv2D</code>, <code>ai.MaxPool2D</code>, <code>ai.Flatten</code>, <code>ai.Embedding</code>, <code>ai.TransformerBlock</code>, BatchNorm, LoRA <code>attach_lora</code>/<code>merge_lora</code></td></tr>
        <tr><td>Compile &amp; train</td><td><code>model.compile(optimizer=..., loss=..., metrics=[...])</code>, <code>fit</code> (history dict, <code>resume</code>, <code>checkpoint</code>, early stopping, schedules), <code>evaluate</code>, <code>predict</code>, <code>predict_classes</code>, <code>predict_proba</code>, <code>summary</code></td></tr>
        <tr><td>Optimizers &amp; losses</td><td>SGD/Adam/AdamW; CrossEntropy (with label smoothing), MSE, Huber, MAE, BCE variants; metrics accuracy/mae/mse</td></tr>
        <tr><td>Data</td><td><code>Dataset.from_csv</code>, <code>from_json</code>, <code>from_jsonl</code>, <code>from_arrays</code>, <code>from_tensor</code>, <code>from_images</code>, <code>from_text</code>; <code>split</code>, <code>take</code>, shuffle/normalize/batch helpers</td></tr>
        <tr><td>Persistence</td><td><code>model.save(path)</code>, <code>ai.load_model(path)</code>, <code>ai.save_model</code>, <code>ai.save_checkpoint</code>/<code>load_checkpoint</code> (format <code>nyxo.model.v1</code>, magic <code>NYXOMOD1</code>)</td></tr>
      </tbody>
    </table></div>
    <p class="small">Limits: <code>nyxo.ai</code> runs on the interpreter/VM tier and is rejected by native AOT; <code>audio.transcribe</code>/<code>audio.speak</code> raise <code>NotImplementedError</code>; saving a model with unmerged LoRA adapters raises <code>NotImplementedError</code> (call <code>merge_lora()</code> first); custom <code>ai.Model</code> subclasses cannot be checkpointed.</p>

    <h2 id="architecture">Architecture at a glance</h2>
    <p>Twelve workspace crates (plus the benchmark harness under <code>benchmarks/ai/harness</code>):</p>
    <div class="table-wrap"><table>
      <thead><tr><th scope="col">Crate</th><th scope="col">Role</th></tr></thead>
      <tbody>
        <tr><td><code>nyx_runtime</code></td><td>Lexer/parser bridge, tree-walking interpreter, bytecode VM, specialization, native JIT, AI object bridge for <code>nyx_ai</code>/<code>nyxo.ai</code>, stdlib modules, unified strategy engine.</td></tr>
        <tr><td><code>nyxo_cli</code></td><td>The <code>nyxo</code> executable: run/profile/check/build/strategy/coverage/test/fmt/new/doctor/deploy/verify/ai/repl.</td></tr>
        <tr><td><code>nyx_frontend</code></td><td>Typed-SSA front end shared by the native AOT pipeline (legacy C and UIR backends).</td></tr>
        <tr><td><code>nyx_uir</code></td><td>Unified typed SSA: general values + tensors, verifier, evaluator/interpreter, optimizer with fusion and memory plan, MASM/COFF AOT, tiered JIT.</td></tr>
        <tr><td><code>nyx_tensor</code></td><td>CPU tensors/dtypes/views, AVX1 GEMM and elementwise kernels, thread pool, CPU capabilities, explicit OpenCL 1.1 GPU buffer API.</td></tr>
        <tr><td><code>nyx_autograd</code></td><td>Reverse-mode autograd, gradcheck API.</td></tr>
        <tr><td><code>nyx_nn</code></td><td>Layers, losses, optimizers, LoRA, tokenizer, <code>CausalLM</code>/transformer, quantization, inference engines, HF/Safetensors/GGUF/ONNX subsets.</td></tr>
        <tr><td><code>nyx_aig</code></td><td>AI graph IR, optimizer/fusion, compiled CPU executor, explicit OpenCL graph subset, UIR bridge (<code>run_uir</code>).</td></tr>
        <tr><td><code>nyx_agents</code></td><td>Providers/transports, tools and policies, agent loop, workflows, memory, retrieval, exact vector index and HNSW-style ANN index.</td></tr>
        <tr><td><code>nyx_media</code></td><td>PNG/BMP/PPM image decode/encode and ops, WAV audio, FFT/STFT/log-mel/MFCC; exposed to NYXO via <code>nyxo.ai</code> vision/audio/video helpers where implemented.</td></tr>
        <tr><td><code>nyx_data</code></td><td>Columnar table engine: filter, stable sort, group-by, hash join, CSV/JSONL, deterministic split.</td></tr>
        <tr><td><code>nyx_json</code></td><td>Strict JSON parser/serializer shared across crates.</td></tr>
      </tbody>
    </table></div>

    <h2 id="uir">Unified compiler and runtime (Mission 5 + Project Eternity)</h2>
    <p><code>nyx_uir</code> is one typed SSA shared by the native pipeline, AOT, JIT and <code>nyx_aig</code>:</p>
    <ul class="clean-list">
      <li><strong>IR:</strong> general values (Int, BigInt, Float32/64, Complex, Bool, Str, Bytes, containers, objects, functions, closures, exceptions, modules) and tensors (dtype, shape, layout, device, ownership, quantisation) with effect/assumption metadata and a verifier.</li>
      <li><strong>Backends:</strong> reference evaluator, interpreter, standalone MASM/COFF AOT (<code>ml64</code> + GNU <code>ld</code> + MinGW CRT, no C compiler), and a tiered JIT using MASM-generated code with profiling, hot thresholds, argument guards, deopt/invalidate/reprofile, bounded cache and interpreter fallback.</li>
      <li><strong>Optimizer:</strong> scalar/tensor/cross-domain passes, F64 single-use fusion, cost-aware fusion that declines multi-dimensional broadcast chains, liveness memory planning, and a tiled vector-slot fused elementwise evaluator (64 slots, tile 256).</li>
      <li><strong>Bridges:</strong> legacy native IR &rarr; UIR (<code>NYXO_AOT_BACKEND=uir</code> or no C compiler); <code>nyx_aig</code> &rarr; UIR (<code>run_uir</code>, <code>NYXO_AIG_BACKEND=uir|unified</code>).</li>
      <li><strong>Observability:</strong> <code>nyxo coverage</code> and <code>nyxo strategy</code> report per-function plans and honest fallbacks.</li>
    </ul>
    <div class="callout warn">
      <strong class="title">UIR limits</strong>
      <p>AOT/JIT cover only the scalar subset (no BigInt, tensors, containers, closures, exceptions, general I/O or float <code>Mod</code>; AOT only supports constant-string <code>Print</code>). UIR execution is CPU-only. Parameterised source functions with unproven integer ranges become BigInt and run in the interpreter. <code>nyxo.ai</code> and training do not lower to UIR (<code>lowered_to_uir=false</code>). The UIR interpreter still loses to CPython on scalar sum and BigInt loops, and <code>elem_chain</code> still loses to NumPy. See <a href="benchmarks.html">Protocol 6.0</a>.</p>
    </div>

    <h2 id="ai-stack">AI engine, models and inference</h2>
    <div class="grid cols-2">
      <div class="card">
        <h3>Numerics &amp; autograd</h3>
        <ul class="clean-list">
          <li>Dtypes F16/BF16/F32/F64/I8/I16/I32/I64/U8/U32/Bool; F16/BF16 are storage formats computed in f32.</li>
          <li>Broadcasting, views, matmul/bmm, conv2d/pool2d, softmax, LayerNorm/RMSNorm, embedding.</li>
          <li>AVX1 runtime dispatch (this host has no AVX2/FMA), packed-B 4x16 GEMM microkernel, worker pool, packed-panel cache.</li>
          <li>Autograd with gradient accumulation, <code>no_grad</code>, broadcasting gradients and a finite-difference gradcheck API. No higher-order gradients.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Training</h3>
        <ul class="clean-list">
          <li><code>nyxo.ai</code> high-level API and the lower-level <code>nyx_ai</code> API (<code>Trainer</code>, <code>DataLoader</code>, <code>CausalLmDataset</code>).</li>
          <li>Gradient accumulation (partial final group scaled correctly), clipping, validation metrics, deterministic seeded shuffle, resume from checkpoints including dropout state.</li>
          <li><code>Trainer</code> is F32-only; non-F32 is rejected explicitly. No mixed precision/AMP, no fused optimizer kernels.</li>
          <li>LoRA adapters on linear/attention/MLP projections with merge; no PEFT/QLoRA tooling.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Transformers &amp; generation</h3>
        <ul class="clean-list">
          <li><code>CausalLM</code>: RoPE, MHA/GQA, causal mask, GELU/SiLU/SwiGLU FFN, pre/post-norm and KV cache; CPU-only, bounded by config <code>max_seq_len</code>.</li>
          <li>Greedy, temperature, top-k, top-p, repetition penalty, stop sequences, EOS and streaming; no beam search.</li>
          <li><code>fused_attention</code> is a CPU online-softmax kernel with GQA and causal bounds &mdash; explicitly not FlashAttention.</li>
          <li>Weight-only INT8/INT4 quantization (per-tensor/per-channel/group-32, symmetric/affine) with fused CPU <code>quantized_matmul</code>; no activation quantization, integer GEMM or quantized training.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Inference engines</h3>
        <ul class="clean-list">
          <li><code>InferenceEngine</code>/<code>CausalLMEngine</code>: no autograd tape, cached prefill/decode, greedy generation, optional weight-only quantized linear layers.</li>
          <li>OpenCL 1.1 GPU backend exists for raw tensor ops and an explicit f32 graph subset; it is not integrated with autograd, <code>nyx_nn</code>, training, UIR or <code>nyxo.ai</code>.</li>
          <li>CUDA backend: unavailable, explicit errors only. No GPU performance claim in Protocol 6.0.</li>
          <li>Model references: tiny random models and manual NumPy/ONNX Runtime cross-checks; no external pretrained LLM weights are bundled.</li>
        </ul>
      </div>
    </div>

    <h2 id="checkpoints">Checkpoints, formats and interop</h2>
    <div class="table-wrap"><table>
      <thead><tr><th scope="col">Area</th><th scope="col">Status and subset</th></tr></thead>
      <tbody>
        <tr><td><code>nyxo.ai</code> checkpoints</td><td><code>nyxo.model.v1</code> (magic <code>NYXOMOD1</code>) with JSON header, parameter payload and SHA-256 integrity check; resume supported. Built-in model graphs only; custom <code>ai.Model</code> save/load is unsupported.</td></tr>
        <tr><td>Trainer checkpoints</td><td><code>model.safetensors</code>, <code>optimizer.safetensors</code>, <code>train_config.json</code>, <code>train_state.json</code> (includes dropout seed/counter); resume restores weights, optimizer moments and dropout sequence.</td></tr>
        <tr><td>Safetensors</td><td>Implemented read/write, validated with independent fixtures and an independent Python reader.</td></tr>
        <tr><td>GGUF</td><td>Partial: F32/F16/BF16 and Q8_0 read; F32/F16/BF16 write + Q8_0 quantizer; other quant types and v2 rejected explicitly. Not cross-checked with llama.cpp.</td></tr>
        <tr><td>ONNX</td><td>Own executor for a small op subset (<code>MatMul, Gemm, Add, Sub, Mul, Div, Relu, Sigmoid, Tanh, Softmax, Reshape, Transpose, Constant</code>); no dynamic CausalLM loading. External ONNX Runtime 1.30.0 was used as reference in historical Protocol 3.0.</td></tr>
        <tr><td>Hugging Face assets</td><td>Partial Llama/Mistral-style <code>config.json</code> + state-dict mapping for a small subset; rejects MoE, sliding window, RoPE scaling, QK-norm and sharded checkpoints. Tokenizer: ByteLevel BPE subset of <code>tokenizer.json</code>.</td></tr>
      </tbody>
    </table></div>

    <h2 id="agents-data">Agents, RAG, media and data</h2>
    <div class="grid cols-2">
      <div class="card">
        <h3>Agents &amp; RAG</h3>
        <ul class="clean-list">
          <li>Mock/Echo providers and an OpenAI-compatible chat-completions adapter with retries, rate limiting and SSE streaming. Hosted API calls are <strong>untested</strong> (no API key); local HTTP/TLS servers and WinHTTP HTTPS transport are tested.</li>
          <li>Tools: calculator, JSON query, file read/write/list; enable/disable, atomic call budgets, approval callbacks, timeouts, sandbox path confinement and network denial, redacted audit logs. Path confinement is not an OS sandbox.</li>
          <li>Workflows with parallel/conditional/checkpoint steps; in-process memory store; exact <code>VectorIndex</code> with metadata filters and JSON persistence; from-scratch HNSW-style <code>AnnIndex</code> (Rust API).</li>
          <li>No external vector database adapters, no distributed execution, and no claim of production-grade hosted LLM orchestration.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Media &amp; data</h3>
        <ul class="clean-list">
          <li><strong>Images:</strong> PNG (8-bit, non-interlaced), 24/32-bit BMP, PPM/PGM; resize, crop, grayscale, tensor conversion, patchify. JPEG/GIF/WebP, 16-bit and interlaced PNG are explicitly unsupported.</li>
          <li><strong>Audio:</strong> WAV PCM 8/16/24/32-bit and float; mono, linear resample, FFT/STFT/Hann, HTK mel filterbank, log-mel, DCT-II MFCC. No MP3/FLAC/Opus, no speech recognition or synthesis.</li>
          <li><strong>Data:</strong> <code>nyx_data</code> columnar tables: typed columns, filter, stable sort, group-by, hash join, CSV/JSONL, seeded split. No Parquet/ORC/Avro/Arrow, SQL layer or out-of-core streaming.</li>
          <li><code>nyx_media</code>/<code>nyx_data</code> core APIs are Rust-level; <code>nyxo.ai</code> exposes the documented vision/audio/video helpers that exist today.</li>
        </ul>
      </div>
    </div>

    <h2 id="docs-map">Documentation map</h2>
    <div class="table-wrap"><table>
      <thead><tr><th scope="col">Document</th><th scope="col">Contents</th></tr></thead>
      <tbody>
        <tr><td><a href="{REPO_URL}/blob/main/README.md" rel="noopener">README.md</a></td><td>Project overview, quick start, tiers, AOT/JIT and performance summary.</td></tr>
        <tr><td><a href="{REPO_URL}/blob/main/docs/ai/README.md" rel="noopener">docs/ai/README.md</a></td><td>AI stack quick start and API reference.</td></tr>
        <tr><td><a href="{REPO_URL}/blob/main/docs/ai/STATUS.md" rel="noopener">docs/ai/STATUS.md</a></td><td>Per-component implemented / partial / unavailable matrix with tests and evidence.</td></tr>
        <tr><td><a href="{REPO_URL}/blob/main/docs/ai/ARCHITECTURE.md" rel="noopener">docs/ai/ARCHITECTURE.md</a></td><td>Crate layout, runtime bridge, tensor/autograd/nn/agents/RAG internals.</td></tr>
        <tr><td><a href="{REPO_URL}/blob/main/docs/ai/TRAINING.md" rel="noopener">docs/ai/TRAINING.md</a></td><td>Datasets, training loops, optimizers, losses, schedules, checkpoints, LoRA.</td></tr>
        <tr><td><a href="{REPO_URL}/blob/main/docs/ai/BENCHMARKS.md" rel="noopener">docs/ai/BENCHMARKS.md</a></td><td>Benchmark methodology and how to read Protocol 5.0 and historical numbers.</td></tr>
        <tr><td><a href="{REPO_URL}/blob/main/benchmarks/ai/AI_BENCHMARK_PROTOCOL_6.md" rel="noopener">AI_BENCHMARK_PROTOCOL_6.md</a></td><td>Frozen Protocol 6.0 rules, results, contamination disclosures and verification.</td></tr>
        <tr><td><a href="{REPO_URL}/blob/main/docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md" rel="noopener">Project Eternity final report</a></td><td>30-topic final report: optimizations, Protocol 6.0, website, tests, security, limitations.</td></tr>
        <tr><td><a href="{REPO_URL}/blob/main/docs/ai/NYXO_PROJECT_OMEGA_FINAL_REPORT.md" rel="noopener">Project Omega final report</a></td><td>Frozen Mission 5 report (Protocol 5.0).</td></tr>
        <tr><td><a href="{REPO_URL}/tree/main/docs/adr" rel="noopener">ADR index</a></td><td>Architecture decision records 0001&ndash;0028.</td></tr>
      </tbody>
    </table></div>
  </div>
</section>
"""

# --------------------------------------------------------------------------
# examples.html
# --------------------------------------------------------------------------
EXAMPLES_BODY = f"""
<section class="hero compact">
  <div class="wrap">
    <p class="eyebrow">Examples</p>
    <h1>Programs that run, with the outputs they actually produced.</h1>
    <p class="lead">Every example on this page exists in the repository and prints a computed success flag. Nothing here is pseudo-code or a placeholder command.</p>
  </div>
</section>

<section class="section">
  <div class="wrap">
    <h2>Hello, tiers and the unified compiler</h2>
    <div class="two-col">
      <div>
        {code('''print("Hello, World!")''', "examples/hello.nyx")}
        {code('''# tier 0 interpreter / tier 3 native JIT (default)
nyxo run --tier 0 examples/hello.nyx
nyxo run --tier 3 examples/hello.nyx
nyxo profile --json examples/hello.nyx

# Mission 5 unified compiler visibility
nyxo coverage examples/hello.nyx --json
nyxo strategy examples/hello.nyx --override auto --run --hot 1
nyxo strategy examples/hello.nyx --override aot --run   # standalone MASM executable''', "CLI")}
      </div>
      <div>
        <p><code>examples/hello.nyx</code> prints <code>Hello, World!</code>. The tiered runtime keeps the original tree-walking interpreter as the reference semantics and adds the bytecode VM, integer specialization and JIT.</p>
        <p><code>nyxo coverage</code> reports which functions lower to UIR and whether AOT covers them; <code>nyxo strategy</code> shows the selected tier/backend per function and can execute it. Standalone AOT requires a zero-argument scalar entry point (plus a whitelisted constant-string <code>print</code>); it has no interpreter fallback.</p>
        <div class="callout warn">
          <strong class="title">AOT/JIT scope</strong>
          <p>Scalar integers/floats/booleans only. BigInt, tensors, containers, closures, exceptions and general I/O are rejected with explicit reasons. Float <code>Mod</code> is unsupported. <code>nyxo.ai</code> programs are interpreter/VM-only.</p>
        </div>
      </div>
    </div>
  </div>
</section>

<section class="section alt" id="ai-workflow">
  <div class="wrap">
    <div class="section-head">
      <p class="kicker">Four-line AI workflow</p>
      <h2>Real training, real updates, validated checkpoints</h2>
      <p class="lead-sm">The release-binary probe: a 12-row CSV with three classes, <code>Dense(2,16)-GELU-Dense(16,3)</code> (99 parameters), AdamW, 40 epochs. Each claim is checked in the program itself, not asserted by the website.</p>
    </div>
    {code(FOUR_LINE, "train.nyx")}
    <div class="grid cols-2">
      <div>
        {code('''params: 99 tensors: 4 changed_tensors: 4
loss_first: 1.110178 loss_last: 0.000506 decreased: True
acc_first: 0.3333 acc_last: 1.0
param_w0: 0.347588 -> 0.538174
reload_preds_equal: True reload_loss_equal: True
preds: [1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0]
TRAIN_PROBE_OK''', "train.nyx stdout")}
      </div>
      <div>
        {code('''loaded: True cpu 99 4
infer_first_probs: [0.0, 1.0, 0.0] sum: 1.0
infer_preds: [1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0]
body_tamper_rejected: True | checkpoint integrity check failed: optimizer sha256 ... does not match header ...
header_tamper_rejected: True | checkpoint architecture is missing 'out_features'
missing_rejected: True | cannot read 'does_not_exist.nyxk': ... (os error 2)
INFER_PROBE_OK''', "infer.nyx stdout (separate process)")}
      </div>
    </div>
    <p class="small">Verified with <code>nyxo.exe</code> SHA-256 <code>5b95b3d5...a343ec</code> on 2026-12-29. The four core statements are the model definition, <code>compile</code>, <code>Dataset.from_csv</code> and <code>fit</code>; the import, parameter checksum, <code>save</code> and reload lines are the verification harness around them.</p>
  </div>
</section>

<section class="section" id="mission4">
  <div class="wrap">
    <div class="section-head">
      <p class="kicker">Mission 4 examples A&ndash;F</p>
      <h2>Six executable programs, refreshed with the Project Eternity release binary</h2>
      <p class="lead-sm">From <code>examples/ai/mission4/</code>: tabular classification, regression, image classification, a character-level transformer LM, LoRA fine-tuning and inference. Every script prints a computed <code>X_OK True</code> line.</p>
    </div>
    {examples_table()}
    <p>Run them all (rewrites the recorded results):</p>
    {code('''$env:PYTHONUTF8 = '1'
python examples/ai/mission4/run_examples.py --bin E:/nyxo-target/x86_64-pc-windows-gnu/release/nyxo.exe''', "PowerShell")}
    <p>Highlights from the recorded stdout:</p>
    <ul class="clean-list">
      <li><strong>A &mdash; classification:</strong> 48 rows, 3 classes, 371 params; train loss 0.9285 &rarr; 0.0803, accuracy 0.7222 &rarr; 1.0; reload predictions and loss equal.</li>
      <li><strong>B &mdash; regression:</strong> MSE loss 3.9089 &rarr; 0.00069; Huber 1.1941 &rarr; 0.00083; MAE 1.6513 &rarr; 0.0419; reload predictions max diff 0.0.</li>
      <li><strong>C &mdash; images:</strong> 16 generated PNGs (8A&ndash;8A&ndash;1), 402 params; loss 0.6133 &rarr; 0.0; validation accuracy 1.0; reload equal.</li>
      <li><strong>D &mdash; tiny transformer LM:</strong> 2,216 params; loss 1.5173 &rarr; 0.0; accuracy 0.51 &rarr; 1.0; greedy continuation <code>ghabcdefghabcdef</code>; reload logits/generation equal.</li>
      <li><strong>E &mdash; LoRA:</strong> frozen base adapted to flipped labels, accuracy 0.0 &rarr; 1.0 with 72 adapter params; unmerged save raises an explicit error mentioning <code>merge_lora</code>; merged reload equal.</li>
      <li><strong>F &mdash; inference:</strong> 62 params; batch vs single max diff 0.0; missing checkpoint raises; CLI <code>nyxo ai infer</code> returns <code>1</code> for <code>0.8,0.9</code> and <code>0</code> for <code>-0.9,-0.8</code>.</li>
    </ul>
  </div>
</section>

<section class="section alt">
  <div class="wrap">
    <h2>CLI AI workflow</h2>
    <p>Scaffold a project, check the sources, train with a saved checkpoint and run inference through the real CLI entry points:</p>
    {code('''nx ai init demo-ai
cd demo-ai
nx ai check main.nyx train.nyx infer.nyx
nx ai train train.nyx --epochs 4 --batch-size 8 --lr 0.02 --checkpoint model.nyxk
nx ai infer infer.nyx --input "0.1,0.2" --checkpoint model.nyxk''', "PowerShell (nx = path to built nyxo.exe)")}
    <h2 class="mt-2">Ten inherited AI examples</h2>
    <p>These live under <code>examples/ai/</code> and exercise the lower-level <code>nyx_ai</code> API:</p>
    <div class="table-wrap"><table>
      <thead><tr><th scope="col">Example</th><th scope="col">Shows</th></tr></thead>
      <tbody>
        <tr><td><code>01_tensor_basics.nyx</code></td><td>Shapes, dtypes, broadcasting, views, reductions, softmax/LayerNorm/RMSNorm, embedding, device reporting</td></tr>
        <tr><td><code>02_autograd_gradcheck.nyx</code></td><td><code>Var</code> graphs, finite-difference gradient checks, broadcasting gradients, <code>no_grad</code>, MLP training</td></tr>
        <tr><td><code>03_neural_networks.nyx</code></td><td>Sequential/Linear/ReLU, AdamW + MSE loop, state-dict Safetensors round trip, classifier, Embedding, Conv2d/AvgPool2d, RNN/LSTM, TrainConfig JSON</td></tr>
        <tr><td><code>04_transformer_lm.nyx</code></td><td>BPE tokenizer, tiny GQA CausalLM, KV-cache equivalence, sampling, greedy generation, save/load</td></tr>
        <tr><td><code>05_agents_tools.nyx</code></td><td>MockProvider, tool registry, policies/approval, workflows, checkpoints, streaming, memory</td></tr>
        <tr><td><code>06_rag_vector_search.nyx</code></td><td>Documents, chunking, hashing embeddings, vector search, metadata filters, retrieval context</td></tr>
        <tr><td><code>07_compiled_graph.nyx</code></td><td>Graph optimization, kernel/memory plans, compiled execution, CUDA error boundary, explicit OpenCL subset</td></tr>
        <tr><td><code>08_interop_formats.nyx</code></td><td>Safetensors, GGUF Q8_0, ONNX MLP subset, tokenizer JSON round trips</td></tr>
        <tr><td><code>09_aot_tensors.nyx</code></td><td>CPU-only <code>nyx_ai</code> subset that runs under the interpreter and legacy C AOT (C compiler required; unavailable on the reference host)</td></tr>
        <tr><td><code>10_inference_quantization.nyx</code></td><td>INT8/INT4 weight-only quantization, reference vs fused attention, HF interop, cached InferenceEngine decode</td></tr>
      </tbody>
    </table></div>
  </div>
</section>
"""

# --------------------------------------------------------------------------
# benchmarks.html
# --------------------------------------------------------------------------
BENCH_BODY = f"""
<section class="hero compact">
  <div class="wrap">
    <p class="eyebrow">Benchmarks &middot; Protocol 6.0</p>
    <h1>Measured, audited, and reported with the losses left in.</h1>
    <p class="lead">A new frozen protocol re-ran the 25 Protocol 5.0 compiler/runtime/tensor/training rows after Project Eternity's optimizations. No Protocol 2.5&ndash;5.0 artifact was modified.</p>
  </div>
</section>

<section class="section tight">
  <div class="wrap grid cols-4">
    {stat_card("25 / 25", "rows valid (24 matched + 1 NYXO-ONLY)")}
    {stat_card("307 / 307", "row-level validation checks passed; 9/9 global; 9/9 audit")}
    {stat_card("4 &times; 30", "ABBA blocks &times; measured repetitions per row, 3 warm-ups")}
    {stat_card("0", "INVALID verdicts; audit_ok=true")}
  </div>
</section>

<section class="section">
  <div class="wrap">
    <h2>Method in one paragraph</h2>
    <p>Each of 4 fresh-process blocks runs NYXO and the reference in ABBA order (8 process steps). Every row does 3 unmeasured warm-ups and 30 individually timed repetitions per process, pooled to 120 samples per side. The primary location is the pooled median; 95% CIs for S = median(T_ref)/median(T_NYXO) use seeded percentile bootstrap (2,000 resamples per side), and the two-sided Mann-Whitney U p-value is evaluated at &alpha; = 0.01. A row is <strong>NYXO WIN</strong> only if S &gt; 1, the bootstrap CI lower bound &gt; 1 and p &lt; 0.01; <strong>NYXO LOSS</strong> if the mirror conditions hold; otherwise it is a <strong>STATISTICAL TIE</strong>. Rows without a reference are <strong>NYXO-ONLY</strong> and are never counted as wins or losses. Output fingerprints and semantic checks must pass before timing is eligible. References are executable manual CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34 code from the pinned <code>python_baseline_m5.py</code> generator.</p>
    <div class="callout info">
      <strong class="title">Verdict totals: 6 WIN / 12 LOSS / 6 TIE + 1 NYXO-ONLY</strong>
      <p>Strict per-tier verdicts across 24 matched rows. Prose must exclude the two <code>mlp_relu</code> WINs (disclosed Python reference anomaly), leaving 4 wins, 12 losses and 6 ties + 1 NYXO-ONLY; the machine verdicts stand as computed.</p>
    </div>
    <h3>Tier summary</h3>
    {tier_table()}
    <h3>Domain summary</h3>
    {domain_table()}
  </div>
</section>

<section class="section alt">
  <div class="wrap">
    <h2>All 25 rows</h2>
    <p class="small">Row IDs retain the <code>m5.</code> prefix because Protocol 6.0 inherits the workload definitions unchanged for direct row-by-row comparison.</p>
    {full_rows_table()}
    <h3>What changed since Protocol 5.0</h3>
    <p>The optimization commit <code>0894692</code> changed only the code paths below; cross-campaign comparisons are not controlled A/B runs, so read the same-campaign pair as the primary evidence.</p>
    {m5_vs_m6_table()}
    <p class="table-note">Frozen Protocol 5.0 and Protocol 6.0 values side by side. Rows not listed here did not change in code path but still moved with shared-host noise; all 25 are in the JSON.</p>
    <div class="grid cols-3">
      <div class="callout ok" style="margin:0">
        <strong class="title">Fusion now helps</strong>
        <p>Protocol 5.0: fused <code>elem_chain</code> was +35.69% slower than unfused (2.4134 &rarr; 3.2748 ms). Protocol 6.0: fused is &minus;27.75% faster (1.6774 &rarr; 1.2119 ms, p = 0.0, bit-identical output).</p>
      </div>
      <div class="callout ok" style="margin:0">
        <strong class="title">Interpreter hot path</strong>
        <p>Sum-loop interpreter dropped from 84.17 ms (S 0.2056) in Protocol 5.0 to 51.24 ms (S 0.4064) in Protocol 6.0, about 1.6&times; cross-campaign and 2.0&times; in the earlier scratch comparison; it remains a loss to CPython's 20.82 ms.</p>
      </div>
      <div class="callout warn" style="margin:0">
        <strong class="title">Still losing</strong>
        <p>Both <code>elem_chain</code> rows (S 0.4829 / 0.6930), both interpreters (S 0.4064 / 0.2331), training tie (S 1.0627), and 8 integrated rows. UIR (<code>aig_uir</code>) still loses more often than legacy AIG.</p>
      </div>
    </div>
  </div>
</section>

<section class="section">
  <div class="wrap">
    <h2>Supplementary pairs (NYXO-internal)</h2>
    {pairs_table()}

    <h2>Disclosures you must read before quoting a number</h2>
    <div class="callout warn">
      <strong class="title">1. Python reference MLP anomaly</strong>
      <p>The pinned NumPy MLP reference produced bimodal samples in this campaign (roughly 0.6 ms fast samples mixed with 15&ndash;39 ms slow samples), giving reference medians of 5.33&ndash;32.23 ms in the four blocks versus 0.43&ndash;0.79 ms in Protocol 5.0. A manual re-execution right after the campaign reproduced it: <code>m5.aig_legacy.mlp_relu</code> median 12.29 ms (raw 0.60&ndash;38.66 ms), <code>m5.aig_uir.mlp_relu</code> median 14.97 ms (raw 0.60&ndash;39.26 ms). This is a shared-host OpenBLAS thread-scheduling artifact; no changed NYXO code participates in those MLP graph rows. The two MLP rows therefore pass the strict rule as NYXO WINs but are <strong>not cited as NYXO performance wins</strong>; Protocol 5.0 recorded MLP losses (S 0.3970 / 0.3612).</p>
    </div>
    <div class="callout warn">
      <strong class="title">2. Shared-host noise and an honest rerun</strong>
      <p>One earlier complete Protocol 6.0 campaign was executed and superseded before freezing because it showed the same reference MLP anomaly and concurrent desktop/browser processes were consuming CPU. The frozen <code>raw_m6/</code> directory is the second complete ABBA campaign, run with the same binaries and scripts. Several unchanged rows still shifted versus Protocol 5.0 (for example both softmax pairs moved from losses to ties; training moved from S 0.6049 loss to S 1.0627 tie). Trust same-campaign comparisons and large repeated effects over small cross-campaign deltas.</p>
    </div>
    <div class="callout info">
      <strong class="title">3. What was not measured</strong>
      <p>No PyTorch, TensorFlow, JAX, PEFT, Transformers, FAISS, hnswlib, LangChain, llama.cpp, CUDA, C++ or Rust baseline exists in Protocol 6.0. GPU execution is not benchmarked here. No energy counters, no single cross-tier score and no pooled headline are produced.</p>
    </div>

    <h2>Raw artifacts, hashes and reproduction</h2>
    {code('''$env:CARGO_TARGET_DIR = 'E:/nyxo-target'
cargo build --release --offline -p nyx_ai_bench -j 1
python benchmarks/ai/run_campaign_m6.py --harness E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench.exe
python benchmarks/ai/compare_results_m6.py''', "PowerShell")}
    <div class="table-wrap"><table>
      <thead><tr><th scope="col">Artifact</th><th scope="col">SHA-256</th></tr></thead>
      <tbody>
        <tr><td><code>benchmarks/ai/benchmark_protocol_m6.json</code></td><td><code>30e56e5fe1ac0f47d417ba0f5f6f7a3a80e8247dc27f7e1ddc2422c8e160ea79</code></td></tr>
        <tr><td><code>benchmarks/ai/AI_BENCHMARK_PROTOCOL_6.md</code></td><td><code>e60ef49f87da563a42d58daa3ee836a304a450a80845ad55c8dfd82ad1bc7c58</code></td></tr>
        <tr><td><code>benchmarks/ai/results/comparison_m6.json</code></td><td><code>eab47fdd0aa8a70419f6438017b592b7d202b21dc56b2b0d45476e393e675575</code></td></tr>
        <tr><td><code>benchmarks/ai/results/comparison_m6.md</code></td><td><code>b8d105c9822630f9c39dfd936306a7dde6f485297b917cc7c8aaea82efd2e87f</code></td></tr>
        <tr><td><code>benchmarks/ai/results/methodology_audit_m6.json</code></td><td><code>f6c262436b09bcd9739f435dd35d5b3579456a3e9c2407474db5ed19e0372360</code></td></tr>
        <tr><td><code>benchmarks/ai/mission6_manifest.json</code></td><td><code>bacd52f15d3661933b8423ce67983bd44a7cda0a37b2a504a15dcd7ccae60dca</code></td></tr>
        <tr><td><code>benchmarks/ai/MISSION_6_SCORECARD.md</code></td><td><code>f8aeeed08f019498f47b1da394b9abe8c7511dc637f408b43918e0bd98bbd0ae</code></td></tr>
        <tr><td><code>nyx_ai_bench.exe</code> (release harness)</td><td><code>8ad67a85fcda921ca1f0ba59c4340b7e4e152c4260f9bc8b2986570c184636a5</code></td></tr>
      </tbody>
    </table></div>
    <p class="small">Campaign window: 2026-12-29T17:35:49Z &rarr; 17:36:22Z, 8/8 steps exit 0. Raw data and logs: <code>benchmarks/ai/results/raw_m6/</code>. The comparator verifies recomputed statistics, record hashes, campaign source hashes, harness hash, and the unchanged hashes of Protocol 2.5/3.0/4.0/5.0 before writing new outputs. <code>methodology_audit_m6.json</code> cannot contain its own hash; the comparator re-reads and hashes the other outputs from disk.</p>

    <h2>Frozen Protocol 5.0 (historical)</h2>
    <p>Protocol 5.0 remains byte-identical as the pre-optimization baseline: <strong>5 NYXO WIN / 19 NYXO LOSS / 0 TIE / 1 NYXO-ONLY / 0 INVALID</strong>; tier geomean S: runtime 0.2876 (n=5), native 14.3542 (n=2), end-to-end 0.6049 (n=1), integrated 0.4435 (n=16). The 9 internal pairs then showed <code>elem_chain</code> fusion +35.69% slower and 7 of 8 AIG rows slower on UIR (matmul &minus;6.03%, p = 0.092, not significant). Protocol 5.0 protocol JSON SHA-256 <code>9b7fa42722656cf57326f130d8134bdc2d820a79897d96bcb68f6036427db18e</code>; comparison JSON <code>ffe43df41d1e3a0332fcb198516eb00680a5b76f44001c3dc3c3fedf319b3bbb</code>.</p>

    <h2>Language benchmarks (separate suite, separate protocol)</h2>
    <p>The numbers above are the AI compiler/runtime protocol. The language-level 18-suite benchmarks are a different suite measured in earlier sessions; they are summarized here for context and are not pooled with Protocol 6.0.</p>
    <div class="table-wrap"><table>
      <thead><tr><th scope="col">Comparison</th><th scope="col">Result</th><th scope="col">Source</th></tr></thead>
      <tbody>
        <tr><td>Tier 3 JIT vs frozen original 0.1.0 interpreter</td><td>10.009&times; geomean, 17/18 suites faster (0.889&times;&ndash;421.56&times;); <code>file_io</code> 12.5% slower vs committed baseline, 1.022&times; vs same-session frozen original</td><td><code>benchmarks/NYXO_PERFORMANCE_REPORT.md</code></td></tr>
        <tr><td>Tier 3 JIT vs CPython 3.14.7</td><td>0.664&times; geomean; faster on 4/18 (<code>fibonacci_recursive</code> 19.14&times;, <code>loops_nested</code> 1.53&times;, <code>integer_arithmetic</code> 1.41&times;, <code>branch_heavy</code> 1.24&times;), tie <code>set_ops</code>, slower on 13; startup 5.12&times;/7.15&times; faster</td><td><code>benchmarks/NYXO_PERFORMANCE_REPORT.md</code></td></tr>
        <tr><td>Tier 3 JIT vs optimized C++ / Rust</td><td>Slower on all 18; geomean 0.011&times; vs C++, 0.012&times; vs Rust</td><td><code>benchmarks/NYXO_PERFORMANCE_REPORT.md</code></td></tr>
        <tr><td>Native AOT vs optimized C++ (31-run set)</td><td>18/18 wins, geomean 2.023&times;; 101-run confirmation 18/18, geomean 2.028&times;, all paired-bootstrap CI lower bounds &gt; 1.0, permutation p = 0.0001</td><td><code>benchmarks/NYXO_PERFORMANCE_REPORT.md</code></td></tr>
        <tr><td>Native AOT vs CPython / Rust</td><td>18/18 wins vs CPython (geomean 121.012&times;); 15/18 vs Rust (geomean 2.217&times;; losses <code>branch_heavy</code> 0.95&times;, <code>object_alloc</code> 0.43&times;, <code>string_ops</code> 0.84&times;)</td><td><code>benchmarks/NYXO_PERFORMANCE_REPORT.md</code></td></tr>
        <tr><td>Native AOT subset limits</td><td>No <code>try/except</code>, closures, generators, comprehensions or arbitrary imports; non-freeing arena; dict iteration in table order; thin margins on <code>branch_heavy</code> (1.03&times;), BigInt (1.06&ndash;1.07&times;), <code>matrix_multiply</code> (1.07&ndash;1.08&times;), <code>file_io</code> (1.08&ndash;1.13&times;); <code>fibonacci_recursive</code> 57.34&times; uses memoisation of pure self-recursion</td><td><code>README.md</code>, performance report</td></tr>
      </tbody>
    </table></div>
  </div>
</section>
"""

# --------------------------------------------------------------------------
# comparisons.html
# --------------------------------------------------------------------------
COMPARE_BODY = f"""
<section class="hero compact">
  <div class="wrap">
    <p class="eyebrow">Comparisons &amp; limitations</p>
    <h1>What NYXO is compared against, and what it cannot do yet.</h1>
    <p class="lead">A benchmark is only as useful as its attribution. This page states every comparison class, what was unavailable on the reference host, and the limits we will not paper over.</p>
  </div>
</section>

<section class="section">
  <div class="wrap">
    <h2>How NYXO compares (Protocol 6.0)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th scope="col">Class</th><th scope="col">Reference</th><th scope="col">What the evidence says</th></tr></thead>
      <tbody>
        <tr><td>Scalar JIT</td><td>CPython 3.14.7</td><td><strong>Wins both rows</strong>: sum loop S {sum_jit['S']:.4f} ({sum_jit['T_NYXO_ms']:.3f} vs {sum_jit['T_ref_ms']:.3f} ms), float loop S {float_jit['S']:.4f} ({float_jit['T_NYXO_ms']:.3f} vs {float_jit['T_ref_ms']:.3f} ms).</td></tr>
        <tr><td>UIR interpreter &amp; BigInt</td><td>CPython 3.14.7</td><td><strong>Losses</strong>: sum loop S 0.4064 (51.238 vs 20.822 ms); BigInt factorial-50 S 0.2331 (0.0266 vs 0.0062 ms).</td></tr>
        <tr><td>Cross-domain scalar+tensor mix</td><td>CPython/NumPy</td><td><strong>Win</strong> S 1.5591 (0.00635 vs 0.0099 ms).</td></tr>
        <tr><td>F64 elementwise chains</td><td>NumPy 2.5.2</td><td><strong>Losses</strong>: unfused S 0.4829 (1.6774 vs 0.8101 ms); fused S 0.6930 (1.2119 vs 0.8398 ms). Internally, fusion now beats unfused by 27.75% with identical fingerprints.</td></tr>
        <tr><td>Training step</td><td>Manual NumPy</td><td><strong>Statistical tie</strong> S 1.0627 (0.1156 vs 0.12285 ms, 4,160 params, loss 0.43433 &rarr; 0.38167, exact match; <code>lowered_to_uir=false</code>).</td></tr>
        <tr><td>8 AIG tensor graphs (legacy &amp; UIR)</td><td>NumPy 2.5.2</td><td><strong>Mixed losses</strong>: matmul 0.6721/0.5867, softmax 1.0941/0.9395 (ties), LayerNorm 1.1126 (tie) / 1.1629 (win), RMSNorm 0.5312/0.4730, MLP S 6.1770/3.6850&dagger;, embedding 0.2100/0.1995, attention 0.9461/0.8528 (ties), fused elementwise 0.1678/0.2957. &dagger;Python reference anomaly, not a win.</td></tr>
        <tr><td>Standalone AOT</td><td>No reference</td><td><strong>NYXO-ONLY</strong> 6.2666 ms, exit 0, stdout <code>20000100000</code>; never counted as a win or loss.</td></tr>
        <tr><td>UIR vs legacy AIG (internal)</td><td>Same-campaign NYXO</td><td>UIR faster on 3 of 9 supplementary pairs (fused elementwise &minus;60.40%, MLP &minus;17.21%, fused <code>elem_chain</code> &minus;27.75%); slower on 6 (matmul +46.62%, LayerNorm +6.49%, RMSNorm +5.45%, embedding +3.92%, attention +2.53%, softmax +0.53%). All fingerprints bit-identical.</td></tr>
      </tbody>
    </table></div>
    <p class="small">Excluding the disclosed MLP anomaly, the strict scorecard is 4 wins, 12 losses and 6 ties across 22 matched rows, plus the 2 contaminated MLP rows and 1 NYXO-ONLY row. Distinct tiers (5 runtime, 2 native, 1 matched end-to-end, 16 integrated) are never pooled.</p>

    <h2>What was not available or not measured</h2>
    <div class="grid cols-2">
      <div class="card">
        <h3>Unavailable on the reference host</h3>
        <ul class="clean-list">
          <li><strong>PyTorch, TensorFlow, JAX, PEFT, Transformers:</strong> not installed offline. No framework parity claim is made; references are manual CPython/NumPy and, in historical Protocol 3.0, ONNX Runtime 1.30.0 (CPU).</li>
          <li><strong>CUDA GPU:</strong> the GeForce GT 730 is compute capability 2.1 and CUDA is not compiled. OpenCL 1.1 on the same GPU is inference-only and limited to raw tensor ops and an explicit f32 graph subset; it is not integrated with autograd, training, UIR or <code>nyxo.ai</code>.</li>
          <li><strong>External AI tooling:</strong> FAISS, hnswlib, LangChain, LangGraph, llama.cpp, Python ONNX, PyTorch, scipy, PyAV, CuPy, PyOpenCL, Polars, PyArrow, DuckDB, Parquet were not available. No comparison against them exists.</li>
          <li><strong>Hosted LLM APIs:</strong> no API key. The OpenAI-compatible adapter, retries, rate limits and SSE streaming are tested against local servers/fixtures only; no hosted call was executed.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Present on the host but not in Protocol 6.0</h3>
        <ul class="clean-list">
          <li>NumPy 2.5.2 / OpenBLAS 0.3.34 is the reference side.</li>
          <li>ONNX Runtime 1.30.0, pandas 3.0.5, Pillow 12.3.0, rapidocr_onnxruntime 1.2.3, OpenCV 5.0.0 and ffmpeg 9.0.1 exist; they were used by earlier protocols (2.5&ndash;3.0) where documented, not by Protocol 6.0.</li>
          <li>Node.js 24 / npm are installed for the VS Code extension build; no live VS Code GUI was available for end-to-end UI testing.</li>
          <li>No C/C++ compiler (<code>cl</code>, <code>gcc</code>, <code>g++</code>, <code>clang</code>) or <code>nvcc</code>: legacy C AOT and <code>deploy --aot</code> cannot run here; UIR&rsquo;s MASM/COFF AOT works.</li>
          <li>No energy counters or GPU hardware counters; no power numbers are reported.</li>
        </ul>
      </div>
    </div>
  </div>
</section>

<section class="section alt">
  <div class="wrap">
    <h2>Language-level comparisons (separate suite)</h2>
    <p>These numbers come from the 18-suite language benchmark report, a different suite measured in earlier sessions &mdash; not from Protocol 6.0.</p>
    <div class="table-wrap"><table>
      <thead><tr><th scope="col">Baseline</th><th scope="col">Tier 3 JIT (default)</th><th scope="col">Native AOT</th></tr></thead>
      <tbody>
        <tr><th scope="row">Frozen original NYXO interpreter</th><td>10.009&times; geomean (17/18 faster)</td><td>Not compared in this report</td></tr>
        <tr><th scope="row">CPython 3.14.7</th><td>0.664&times; geomean; 4/18 faster, 1 tie, 13 slower</td><td>18/18 wins, 121.012&times; geomean</td></tr>
        <tr><th scope="row">Optimized C++</th><td>Slower on 18/18; 0.011&times; geomean</td><td>18/18 wins; 2.023&times; (31-run) and 2.028&times; (101-run confirmation, p = 0.0001)</td></tr>
        <tr><th scope="row">Optimized Rust</th><td>Slower on 18/18; 0.012&times; geomean</td><td>15/18 wins, 2.217&times; geomean; losses <code>branch_heavy</code> 0.95&times;, <code>object_alloc</code> 0.43&times;, <code>string_ops</code> 0.84&times;</td></tr>
      </tbody>
    </table></div>
    <p class="small">Caveats from the report: AOT covers a documented static subset, uses a non-freeing arena, iterates dicts in table order and lacks <code>try/except</code>, closures, generators and comprehensions; the 57.34&times; <code>fibonacci_recursive</code> margin uses memoisation of pure self-recursive integer functions; margins on <code>branch_heavy</code>, BigInt, <code>matrix_multiply</code> and <code>file_io</code> are thin. Source: <code>benchmarks/NYXO_PERFORMANCE_REPORT.md</code> and <code>docs/performance/</code>.</p>

    <h2>Historical protocol line</h2>
    <div class="table-wrap"><table>
      <thead><tr><th scope="col">Protocol</th><th scope="col">Status</th><th scope="col">Headline (for that protocol only)</th><th scope="col">Frozen artifact</th></tr></thead>
      <tbody>
        <tr><td>2.5</td><td>Historical, untouched</td><td>75 rows, 38 matched, 13 wins; 12 GPU rows NYXO-ONLY</td><td><code>benchmark_protocol.json</code> <code>ebcefe0a...</code></td></tr>
        <tr><td>3.0</td><td>Historical, untouched</td><td>75 rows, 63 matched: 59 WIN / 1 LOSS / 3 TIE + 12 GPU NYXO-ONLY</td><td><code>benchmark_protocol_m3.json</code> <code>572005a9...</code></td></tr>
        <tr><td>4.0</td><td>Historical, untouched</td><td>11 rows, 10 matched: 3 WIN / 4 LOSS / 3 TIE + 1 AVI NYXO-ONLY</td><td><code>benchmark_protocol_m4.json</code> <code>559eec70...</code></td></tr>
        <tr><td>5.0</td><td>Frozen baseline for 6.0</td><td>25 rows, 24 matched: 5 WIN / 19 LOSS / 0 TIE + 1 NYXO-ONLY</td><td><code>benchmark_protocol_m5.json</code> <code>9b7fa427...</code></td></tr>
        <tr><td>6.0</td><td>Current (Project Eternity)</td><td>25 rows, 24 matched: 6 WIN / 12 LOSS / 6 TIE + 1 NYXO-ONLY (2 MLP wins contaminated)</td><td><code>benchmark_protocol_m6.json</code> <code>30e56e5f...</code></td></tr>
      </tbody>
    </table></div>
    <p class="small">Protocols are never pooled or re-labelled. Each protocol&rsquo;s own documents are authoritative for its rows.</p>
  </div>
</section>

<section class="section">
  <div class="wrap">
    <h2>Honest limitations by area</h2>
    <div class="grid cols-2">
      <div class="card">
        <h3>Compiler &amp; runtime</h3>
        <ul class="check-list cross-list">
          <li>AOT/JIT are scalar-subset only; BigInt, tensors, containers, closures, exceptions and general I/O are ineligible.</li>
          <li>UIR has no GPU backend; <code>Gpu</code> overrides record a CPU fallback.</li>
          <li>The UIR interpreter is still 2&ndash;4&times; slower than CPython on the measured scalar sum and BigInt loops.</li>
          <li><code>elem_chain</code> fused and unfused both still lose to NumPy.</li>
          <li><code>nyxo.ai</code> and training do not lower to UIR.</li>
          <li>Legacy C AOT and <code>deploy --aot</code> require a C compiler that is absent here.</li>
          <li>Full CPython parity and full standard-library coverage are not claimed; the formatter is parse-validating, not a pretty-printer.</li>
        </ul>
      </div>
      <div class="card">
        <h3>AI, models &amp; training</h3>
        <ul class="check-list cross-list">
          <li>Training is CPU-only, F32-only; mixed precision/AMP, fp16/bf16 compute and loss scaling are unavailable.</li>
          <li>No GPU autograd, no CUDA kernels, no OpenCL path in <code>nyx_nn</code>/<code>nyxo.ai</code>/UIR/training.</li>
          <li>No PyTorch/TensorFlow/JAX/PEFT integration; LoRA exists but no QLoRA/PEFT tooling.</li>
          <li>OpenCL 1.1 on the GT 730 is slower than NYXO CPU on GEMM/attention and no GPU speed claim is made.</li>
          <li>No bundled pretrained LLM weights and no hosted-API execution; transformers are small CPU models with random-seeded tests.</li>
          <li>No FlashAttention, paged attention, beam search or activation quantization; quantization is weight-only inference.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Agents, data, media &amp; interop</h3>
        <ul class="check-list cross-list">
          <li>No hosted LLM provider request has been executed; only local mock/HTTP/TLS test servers.</li>
          <li>No external vector DB adapters; vector search is exact brute force plus an in-crate HNSW-style Rust index (not exposed through <code>nyx_ai.agents</code> persistence).</li>
          <li>Sandboxing is path canonicalisation, not an OS sandbox; deploy checksums are integrity, not signatures.</li>
          <li>GGUF/ONNX/HF/tokenizer support are explicitly partial subsets; no GGUF quant types beyond Q8_0 and no <code>llama.cpp</code> cross-check.</li>
          <li>Media support is limited to documented PNG/BMP/PPM/WAV/FFT/log-mel features; no JPEG/WebP/GIF, MP3/FLAC/Opus, speech recognition or synthesis.</li>
          <li><code>nyx_data</code> has no Parquet/Arrow/SQL/out-of-core support.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Project, website &amp; licence</h3>
        <ul class="check-list cross-list">
          <li>The licence remains unresolved; do not assume an OSI licence.</li>
          <li>All measurements come from one shared offline Windows 10 host (i7-3770, 4C/8T, AVX1 only, no AVX2/FMA); cross-platform scaling is unmeasured.</li>
          <li>Cross-campaign deltas are not controlled single-process A/B comparisons; shared-host noise moved unchanged rows.</li>
          <li>The Python MLP reference anomaly is disclosed and its apparent NYXO wins are not claimed.</li>
          <li>This website is static documentation generated from repository artifacts; it has no analytics, trackers, ads, backlink schemes or ranking claims.</li>
          <li>Website publication depends on GitHub Pages being enabled for this repository; page content is verified locally with a headless browser, and deployment status is recorded in the repository&rsquo;s final report.</li>
        </ul>
      </div>
    </div>
  </div>
</section>

<section class="section alt">
  <div class="wrap">
    <h2>Reference host and software</h2>
    <div class="grid cols-2">
      <div class="table-wrap" style="margin-top:0"><table>
        <thead><tr><th scope="col">Hardware</th><th scope="col">Detail</th></tr></thead>
        <tbody>
          <tr><th scope="row">OS</th><td>Windows 10 Pro 10.0.19045, x86_64</td></tr>
          <tr><th scope="row">CPU</th><td>Intel Core i7-3770, 4 cores / 8 threads, AVX1 only (no AVX2/FMA)</td></tr>
          <tr><th scope="row">RAM</th><td>17,133,076,480 B (~16 GiB)</td></tr>
          <tr><th scope="row">GPU</th><td>NVIDIA GeForce GT 730, OpenCL 1.1 (2 compute units); CUDA cc 2.1 unusable, not compiled</td></tr>
          <tr><th scope="row">Toolchain</th><td>rustc/cargo 1.101.0, target <code>x86_64-pc-windows-gnu</code>; MASM <code>ml64</code>, GNU <code>ld</code>, MinGW-w64 CRT; no C/C++ compiler, no CUDA toolkit</td></tr>
        </tbody>
      </table></div>
      <div class="table-wrap" style="margin-top:0"><table>
        <thead><tr><th scope="col">Software on host</th><th scope="col">Version / note</th></tr></thead>
        <tbody>
          <tr><th scope="row">Python</th><td>CPython 3.14.7</td></tr>
          <tr><th scope="row">NumPy / OpenBLAS</th><td>2.5.2 / 0.3.34 (Protocol 6.0 reference)</td></tr>
          <tr><th scope="row">ONNX Runtime</th><td>1.30.0 (Protocol 3.0 reference; not in 6.0)</td></tr>
          <tr><th scope="row">pandas / Pillow</th><td>3.0.5 / 12.3.0 (historical protocol references; not in 6.0)</td></tr>
          <tr><th scope="row">OpenCV / ffmpeg</th><td>5.0.0 / 9.0.1 present, not used by Protocol 6.0</td></tr>
          <tr><th scope="row">Absent</th><td>torch, tensorflow, jax, peft, transformers, Python onnx, faiss, hnswlib, langchain, llama.cpp, polars, pyarrow, duckdb, scipy, av, cupy, pyopencl; no hosted LLM API key</td></tr>
        </tbody>
      </table></div>
    </div>
  </div>
</section>
"""

# --------------------------------------------------------------------------
# 404.html
# --------------------------------------------------------------------------
NOT_FOUND_BODY = f"""
<section class="center-page">
  <div class="wrap">
    <p class="code-big">404</p>
    <h1>That page is not in the repository.</h1>
    <p class="lead-sm" style="max-width:60ch;margin-inline:auto">The static site has five pages. Choose one of them, or read the source and frozen benchmark artifacts on GitHub.</p>
    <div class="hero-actions" style="justify-content:center">
      <a class="btn btn-primary" href="{ROOT}">Overview</a>
      <a class="btn btn-ghost" style="color:#0f172a;border-color:#b8c6d8;background:#fff" href="{ROOT}docs.html">Docs</a>
      <a class="btn btn-ghost" style="color:#0f172a;border-color:#b8c6d8;background:#fff" href="{ROOT}benchmarks.html">Benchmarks</a>
      <a class="btn btn-ghost" style="color:#0f172a;border-color:#b8c6d8;background:#fff" href="{REPO_URL}" rel="noopener">GitHub</a>
    </div>
  </div>
</section>
"""


# --------------------------------------------------------------------------
# Write everything
# --------------------------------------------------------------------------
def main() -> int:
    pages = {
        "index.html": (PAGE_META["index.html"], INDEX_BODY, {}),
        "docs.html": (PAGE_META["docs.html"], DOCS_BODY, {}),
        "examples.html": (PAGE_META["examples.html"], EXAMPLES_BODY, {}),
        "benchmarks.html": (PAGE_META["benchmarks.html"], BENCH_BODY, {}),
        "comparisons.html": (PAGE_META["comparisons.html"], COMPARE_BODY, {}),
        "404.html": (
            (
                "Page not found - NYXO",
                "The requested page does not exist on the NYXO documentation site.",
            ),
            NOT_FOUND_BODY,
            {"abs_links": True, "noindex": True},
        ),
    }
    written = []
    for filename, ((title, description), body, opts) in pages.items():
        title_full = title if filename in ("index.html", "404.html") else f"{title} | NYXO"
        out = page(filename, title_full, description, body, **opts)
        (SITE / filename).write_text(out, encoding="utf-8", newline="\n")
        written.append(filename)

    urls = [BASE] + [BASE + name for name in pages if name != "404.html" and name != "index.html"]
    sitemap = ['<?xml version="1.0" encoding="UTF-8"?>',
               '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for url in urls:
        priority = "1.0" if url == BASE else "0.8"
        sitemap.append("  <url>")
        sitemap.append(f"    <loc>{esc(url)}</loc>")
        sitemap.append(f"    <lastmod>{BUILD_DATE}</lastmod>")
        sitemap.append("    <changefreq>monthly</changefreq>")
        sitemap.append(f"    <priority>{priority}</priority>")
        sitemap.append("  </url>")
    sitemap.append("</urlset>")
    (SITE / "sitemap.xml").write_text("\n".join(sitemap) + "\n", encoding="utf-8", newline="\n")
    written.append("sitemap.xml")

    print("wrote:")
    for name in written:
        p = SITE / name
        print(f"  {name:22s} {p.stat().st_size:8d} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
