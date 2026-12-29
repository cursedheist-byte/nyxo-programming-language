#!/usr/bin/env python3
"""Static validation for the generated NYXO website.

Checks structure, SEO/crawler metadata, JSON-LD, internal links and anchors,
sitemap/robots consistency, no external assets/trackers, and that the
benchmark tables actually contain every frozen Protocol 6.0 row.

Usage:
    python website/tools/validate_site.py
    python website/tools/validate_site.py --live   # also fetch deployed URLs
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from collections import deque
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse

SITE = Path(__file__).resolve().parents[1]
REPO = SITE.parent
BASE = "https://cursedheist-byte.github.io/nyxo-programming-language/"
ROOT = "/nyxo-programming-language/"
REPO_URL = "https://github.com/cursedheist-byte/nyxo-programming-language"
BUILD_DATE = "2026-12-29"
INDEXABLE = ["index.html", "docs.html", "examples.html", "benchmarks.html", "comparisons.html"]
ALL_PAGES = INDEXABLE + ["404.html"]
EXPECTED_FILES = [
    "index.html", "docs.html", "examples.html", "benchmarks.html", "comparisons.html", "404.html",
    "404.html", "sitemap.xml", "robots.txt", "site.webmanifest", "favicon.svg", ".nojekyll",
    "assets/style.css", "assets/site.js", "assets/og-card.png", "tools/build_site.py",
    "tools/validate_site.py",
]
PLACEHOLDERS = ["lorem ipsum", "todo:", "tbd", "coming soon", "placeholder text", "example.com"]


class PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lang = None
        self.title = ""
        self._in_title = False
        self.metas: list[dict] = []
        self.links: list[dict] = []
        self.scripts: list[dict] = []
        self.anchors: list[dict] = []
        self.imgs: list[dict] = []
        self.ids: list[str] = []
        self.headings: list[tuple[str, str]] = []
        self._heading_tag: str | None = None
        self._heading_buf: list[str] = []
        self._in_jsonld = False
        self.jsonld_blocks: list[str] = []
        self._buf: list[str] = []
        self.tags: list[str] = []

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        self.tags.append(tag)
        if tag == "html":
            self.lang = d.get("lang")
        if "id" in d:
            self.ids.append(d["id"])
        if tag == "title":
            self._in_title = True
        elif tag == "meta":
            self.metas.append(d)
        elif tag == "link":
            self.links.append(d)
        elif tag == "script":
            self.scripts.append(d)
            if d.get("type") == "application/ld+json":
                self._in_jsonld = True
                self._buf = []
        elif tag == "a":
            self.anchors.append(d)
        elif tag == "img":
            self.imgs.append(d)
        elif tag in ("h1", "h2", "h3"):
            self._heading_tag = tag
            self._heading_buf = []
        for key in d:
            if key.lower().startswith("on"):
                self.errors.append(f"inline event handler attribute {key} on <{tag}>")

    errors: list[str]

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        elif tag == "script" and self._in_jsonld:
            self._in_jsonld = False
            self.jsonld_blocks.append("".join(self._buf))
        elif tag == self._heading_tag:
            text = " ".join("".join(self._heading_buf).split())
            self.headings.append((tag, text))
            self._heading_tag = None

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if self._in_jsonld:
            self._buf.append(data)
        if self._heading_tag:
            self._heading_buf.append(data)


def meta_by_name(meta: dict, key: str):
    return meta.get("content") if meta.get("name") == key else None


def meta_by_prop(meta: dict, key: str):
    return meta.get("content") if meta.get("property") == key else None


def parse_page(path: Path):
    p = PageParser()
    p.errors = []
    p.feed(path.read_text(encoding="utf-8"))
    p.close()
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="also fetch deployed URLs over HTTP")
    args = ap.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    # 1. Expected files
    for rel in sorted(set(EXPECTED_FILES)):
        check((SITE / rel).exists(), f"missing expected file: {rel}")
    if errors:
        report(errors, warnings)
        return 1

    # 2. Parse all HTML pages
    parsed: dict[str, PageParser] = {}
    for name in ALL_PAGES:
        p = parse_page(SITE / name)
        parsed[name] = p
        for e in p.errors:
            errors.append(f"{name}: {e}")
        check(p.lang == "en", f"{name}: <html lang> must be 'en', got {p.lang!r}")
        check(bool(p.title.strip()), f"{name}: empty <title>")
        check(len(p.title) <= 70, f"{name}: title longer than 70 chars ({len(p.title)})")
        check(len(p.ids) == len(set(p.ids)), f"{name}: duplicate ids {sorted({i for i in p.ids if p.ids.count(i) > 1})}")

        metas = p.metas
        desc = next((meta_by_name(m, "description") for m in metas if meta_by_name(m, "description")), None)
        check(bool(desc), f"{name}: missing meta description")
        if desc:
            check(40 <= len(desc) <= 185, f"{name}: meta description length {len(desc)} outside 40..185")
        viewport = next((meta_by_name(m, "viewport") for m in metas if meta_by_name(m, "viewport")), None)
        check(bool(viewport and "width=device-width" in viewport), f"{name}: missing responsive viewport meta")
        robots = next((meta_by_name(m, "robots") for m in metas if meta_by_name(m, "robots")), None)
        if name == "404.html":
            check(bool(robots and "noindex" in robots), "404.html: must be noindex")
        else:
            check(bool(robots and "index" in robots and "noindex" not in robots), f"{name}: must be indexable")

        canonical = next((l.get("href") for l in p.links if l.get("rel") == "canonical"), None)
        expected_canonical = BASE if name == "index.html" else BASE + name
        if name == "404.html":
            check(canonical is None, "404.html: should not declare a canonical URL")
        else:
            check(canonical == expected_canonical, f"{name}: canonical {canonical!r} != {expected_canonical!r}")

        og = {meta_by_prop(m, k) for k in ("og:title", "og:description", "og:url", "og:image", "og:type", "og:site_name") for m in metas if meta_by_prop(m, k)}
        for req in ("og:title", "og:description", "og:url", "og:image", "og:type", "og:site_name"):
            check(any(meta_by_prop(m, req) for m in metas), f"{name}: missing {req}")
        if name != "404.html":
            check(any(meta_by_prop(m, "og:url") == expected_canonical for m in metas), f"{name}: og:url mismatch")
        check(any(meta_by_prop(m, "og:image") == BASE + "assets/og-card.png" for m in metas), f"{name}: og:image mismatch")
        check(any(meta_by_name(m, "twitter:card") == "summary_large_image" for m in metas), f"{name}: missing twitter:card")
        check(any(meta_by_name(m, "twitter:title") for m in metas), f"{name}: missing twitter:title")
        check(any(l.get("rel") == "icon" and l.get("href") for l in p.links), f"{name}: missing favicon link")
        check(any(l.get("rel") == "manifest" for l in p.links), f"{name}: missing manifest link")
        check(any(l.get("rel") == "stylesheet" and l.get("href") for l in p.links), f"{name}: missing stylesheet")
        check(any(l.get("rel") == "sitemap" for l in p.links) or name == "404.html", f"{name}: missing sitemap link")
        for img in p.imgs:
            check("alt" in img, f"{name}: <img> without alt")

        # Scripts: only local deferred site.js and JSON-LD; nothing else.
        external_scripts = [s for s in p.scripts if s.get("src") and not s["src"].startswith(BASE) and not s["src"].startswith("assets/")]
        for s in p.scripts:
            src = s.get("src")
            if src:
                check(src in ("assets/site.js", BASE + "assets/site.js", ROOT + "assets/site.js"), f"{name}: unexpected script src {src!r}")
            else:
                check(s.get("type") == "application/ld+json", f"{name}: unexpected inline script (only JSON-LD allowed)")

        # JSON-LD
        check(len(p.jsonld_blocks) == 1, f"{name}: expected exactly 1 JSON-LD block, got {len(p.jsonld_blocks)}")
        for block in p.jsonld_blocks:
            try:
                data = json.loads(block)
                check(data.get("@context") == "https://schema.org", f"{name}: JSON-LD @context")
                graph = data.get("@graph", [])
                types = {g.get("@type") for g in graph}
                check({"WebSite", "WebPage"} <= types, f"{name}: JSON-LD missing WebSite/WebPage ({types})")
                if name == "index.html":
                    check("SoftwareSourceCode" in types, "index.html: JSON-LD missing SoftwareSourceCode")
                elif name != "404.html":
                    check("BreadcrumbList" in types, f"{name}: JSON-LD missing BreadcrumbList")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{name}: invalid JSON-LD: {exc}")

        # Required landmark / skip link
        check("main" in p.ids, f"{name}: missing <main id='main'> target")
        check(any(a.get("class") == "skip-link" for a in p.anchors), f"{name}: missing skip link")
        h1s = [t for tag, t in p.headings if tag == "h1"]
        check(len(h1s) == 1, f"{name}: expected exactly one <h1>, got {len(h1s)}")

        text = (SITE / name).read_text(encoding="utf-8").lower()
        for ph in PLACEHOLDERS:
            check(ph not in text, f"{name}: placeholder text found: {ph!r}")

        # External assets / trackers
        for bad in ("google-analytics", "googletagmanager", "fonts.googleapis", "fonts.gstatic", "cdn.jsdelivr", "unpkg.com", "doubleclick"):
            check(bad not in text, f"{name}: forbidden external asset/tracker reference {bad!r}")

    # 3. Titles and descriptions unique
    titles = [parsed[n].title for n in ALL_PAGES]
    check(len(set(titles)) == len(titles), "page titles are not unique")
    descs = []
    for n in ALL_PAGES:
        d = next((meta_by_name(m, "description") for m in parsed[n].metas if meta_by_name(m, "description")), None)
        descs.append(d)
    check(len(set(descs)) == len(descs), "page descriptions are not unique")

    # 4. Internal links and anchors
    id_map = {n: set(parsed[n].ids) for n in ALL_PAGES}
    graph: dict[str, set[str]] = {n: set() for n in ALL_PAGES}
    for name in ALL_PAGES:
        for a in parsed[name].anchors:
            href = a.get("href")
            if not href:
                errors.append(f"{name}: empty href on <a>")
                continue
            if href.startswith("mailto:"):
                continue
            full = urljoin(BASE + name, href)
            parsed_full = urlparse(full)
            target_base = BASE.rstrip("/")
            if full.startswith(BASE):
                rel = full[len(BASE):]
            elif full.rstrip("/") == target_base:
                rel = ""
            elif full.startswith(ROOT):
                rel = full[len(ROOT):]
            elif full.startswith(REPO_URL):
                continue
            elif parsed_full.scheme in ("http", "https"):
                errors.append(f"{name}: unexpected external link {full} (only repository GitHub links allowed)")
                continue
            elif href.startswith("#"):
                rel = name + href
            else:
                errors.append(f"{name}: cannot resolve link {href!r}")
                continue
            path_part, _, frag = rel.partition("#")
            if path_part == "":
                path_part = "index.html"
            if path_part not in ALL_PAGES:
                if path_part in ("sitemap.xml", "robots.txt", "favicon.svg") and (SITE / path_part).exists():
                    continue
                errors.append(f"{name}: internal link target missing: {href!r}")
                continue
            if path_part != "404.html":
                graph[name].add(path_part)
            if frag and frag not in id_map[path_part]:
                errors.append(f"{name}: broken anchor #{frag} -> {path_part}")

    # Reachability from index
    seen = {"index.html"}
    q = deque(["index.html"])
    while q:
        cur = q.popleft()
        for nxt in graph[cur]:
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    for name in INDEXABLE:
        check(name in seen, f"{name}: not reachable from index.html via internal links")

    # 5. Sitemap and robots
    try:
        tree = ET.parse(SITE / "sitemap.xml")
        root = tree.getroot()
        ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        locs = [el.text for el in root.findall("s:url/s:loc", ns)]
        lastmods = [el.text for el in root.findall("s:url/s:lastmod", ns)]
        expected_locs = [BASE] + [BASE + n for n in INDEXABLE if n != "index.html"]
        check(locs == expected_locs, f"sitemap locs mismatch: {locs}")
        check(all(m == BUILD_DATE for m in lastmods), "sitemap lastmod mismatch")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"sitemap.xml invalid: {exc}")

    robots = (SITE / "robots.txt").read_text(encoding="utf-8")
    check("User-agent: *" in robots, "robots.txt missing User-agent")
    check("Allow: /" in robots, "robots.txt missing Allow: /")
    check(f"Sitemap: {BASE}sitemap.xml" in robots, "robots.txt sitemap URL mismatch")

    # 6. Manifest
    try:
        manifest = json.loads((SITE / "site.webmanifest").read_text(encoding="utf-8"))
        check(manifest.get("start_url") == "./", "manifest start_url")
        for icon in manifest.get("icons", []):
            check((SITE / icon["src"]).exists(), f"manifest icon missing: {icon['src']}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"site.webmanifest invalid: {exc}")

    # 7. Content integrity against frozen artifacts
    m6 = json.loads((REPO / "benchmarks/ai/results/comparison_m6.json").read_text(encoding="utf-8"))
    bench_html = (SITE / "benchmarks.html").read_text(encoding="utf-8")
    for row in m6["results"]:
        check(row["id"] in bench_html, f"benchmarks.html missing Protocol 6.0 row {row['id']}")
    for token in ("25 / 25", "307 / 307", "audit_ok=true", "MLP", "Protocol 5.0"):
        check(token in bench_html, f"benchmarks.html missing expected disclosure token {token!r}")
    index_html = (SITE / "index.html").read_text(encoding="utf-8")
    for token in ("four-line", "1.110178", "0.000506", "No CUDA", "PyTorch"):
        check(token.lower() in index_html.lower(), f"index.html missing expected token {token!r}")

    # 8. Required generated asset sanity
    og = SITE / "assets" / "og-card.png"
    check(og.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "og-card.png is not a PNG")
    svg = (SITE / "favicon.svg").read_text(encoding="utf-8")
    check("<svg" in svg, "favicon.svg invalid")
    check((SITE / ".nojekyll").exists(), ".nojekyll missing")

    if args.live and not errors:
        for name in INDEXABLE:
            url = BASE if name == "index.html" else BASE + name
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "nyxo-site-validator/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    body = resp.read().decode("utf-8", "replace")
                    check(resp.status == 200, f"live {url}: HTTP {resp.status}")
                    check(parsed[name].title in body, f"live {url}: deployed body does not contain the expected title")
                    print(f"live OK {resp.status} {url}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"live check failed for {url}: {exc}")
        for extra in ("robots.txt", "sitemap.xml", "assets/og-card.png"):
            try:
                with urllib.request.urlopen(BASE + extra, timeout=30) as resp:
                    check(resp.status == 200, f"live {extra}: HTTP {resp.status}")
                    print(f"live OK {resp.status} {BASE + extra}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"live check failed for {BASE + extra}: {exc}")

    return report(errors, warnings)


def report(errors: list[str], warnings: list[str]) -> int:
    for w in warnings:
        print(f"WARN  {w}")
    if errors:
        for e in errors:
            if e:
                print(f"FAIL  {e}")
        print(f"site validation: {len(errors)} error(s)")
        return 1
    print("site validation: PASS (6 pages, metadata/JSON-LD, internal links/anchors, sitemap, robots, manifest, Protocol 6.0 rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
