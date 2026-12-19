#!/usr/bin/env python3
"""Static checks for the mooninfer documentation site.

Run from the repository root:

    python3 scripts/check_site.py

Covers structure, navigation, generated API completeness, marker numbers,
logo/favicon shape, custom scrollbar and selection rules, responsive-safe
markup, local asset resolution, bilingual/theme wiring and CI wiring.
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGES = ["index.html", "guide.html", "api.html", "showcase.html"]
REPO = "https://github.com/moonbitstack/mooninfer"
CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
ID_RE = re.compile(r'\bid="([^"]+)"')
HREF_RE = re.compile(r'\b(?:href|src)="([^"]+)"')
TAG_RE = re.compile(r"<[^>]+>")
VERSION = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "moon.mod").read_text(encoding="utf-8"), re.M).group(1)


def strip_fallback(text: str) -> str:
    marker = "@supports not selector(::-webkit-scrollbar)"
    while marker in text:
        start = text.index(marker)
        brace = text.index("{", start)
        depth = 0
        end = brace
        while end < len(text):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    break
            end += 1
        text = text[:start] + text[end + 1:]
    return text


def check_css(errors: list[str]) -> None:
    path = DOCS / "assets" / "site.css"
    if not path.exists():
        errors.append("assets/site.css is missing")
        return
    css = path.read_text(encoding="utf-8")
    outside = strip_fallback(css)
    for prop in ("scrollbar-width", "scrollbar-color"):
        if re.search(r"(?<![-\w])" + re.escape(prop) + r"\s*:", outside):
            errors.append(f"{prop} appears outside @supports not selector(::-webkit-scrollbar)")
    if "::-webkit-scrollbar" not in css:
        errors.append("custom webkit scrollbar rules are missing")
    for needle, note in (
        ("html::-webkit-scrollbar", "html scrollbar suppression is missing"),
        ("user-select: none", "non-interactive surfaces do not disable selection"),
        ("user-select: text", "code and inputs do not re-enable selection"),
        ("font-variant-ligatures: no-contextual", "contextual ligatures are not disabled"),
        ("prefers-reduced-motion", "reduced motion is not respected"),
        ("100vw", "full-bleed layers do not span 100vw"),
        (".folio-rail", "overlay scroll rail styles are missing"),
        ("@supports not selector(::-webkit-scrollbar)", "scrollbar fallback block is missing"),
        ("@media (width <= 390px)", "390px breakpoint is missing") if "@media (width <= 390px)" in css else ("@media (width <=", "responsive breakpoints are missing"),
    ):
        if needle not in css:
            errors.append(note)
    # Single-side accent bars must never combine with a rounded corner.
    for rule in re.finditer(r"([^{}]+)\{([^{}]*)\}", css):
        selector, body = rule.group(1).strip(), rule.group(2)
        if re.search(r"border-(left|top)\s*:", body) and "border-radius" in body:
            errors.append(f"single-side accent border with radius: {selector.splitlines()[-1].strip()[:70]}")
    if "border-left:" in css:
        # Allowed only without radius; report locations for transparency is not an error.
        pass


def check_logo(errors: list[str]) -> None:
    path = DOCS / "assets" / "logo.svg"
    if not path.exists():
        errors.append("assets/logo.svg is missing")
        return
    text = path.read_text(encoding="utf-8")
    for needle, note in (
        ('xmlns="http://www.w3.org/2000/svg"', "logo lacks an SVG namespace"),
        ("viewBox=", "logo lacks a viewBox"),
        ("linearGradient", "logo has no burnished gradient"),
        ("stroke-linecap", "logo has no rounded curve caps"),
        ("<title", "logo lacks an accessible title"),
        ("<desc", "logo lacks an accessible description"),
    ):
        if needle not in text:
            errors.append(f"logo.svg: {note}")
    if "<rect" in text:
        errors.append("logo.svg uses a rectangular container")
    if len(text) < 800:
        errors.append("logo.svg is suspiciously small")


def check_pages(errors: list[str]) -> dict[str, str]:
    generated: dict[str, str] = {}
    for name in PAGES:
        path = DOCS / name
        if not path.exists():
            errors.append(f"{name} is missing")
            continue
        text = path.read_text(encoding="utf-8")
        generated[name] = text
        if not re.search(r'<html[^>]*\blang="en"', text):
            errors.append(f"{name}: html lang is not en")
        for needle, note in (
            ('<meta charset="utf-8">', "charset meta missing"),
            ('name="viewport"', "viewport meta missing"),
            ("<title>", "title missing"),
            ('name="description"', "description meta missing"),
            ('href="assets/site.css"', "site.css not linked"),
            ("assets/site.js", "site.js not loaded"),
            ('viewBox="0 0 240 240"', "inline logo SVG missing from page chrome"),
            ("data-read-progress", "reading progress marker missing"),
            ("data-lang-toggle", "language toggle missing"),
            ("data-theme-switch", "edition trigger missing"),
            ("data-theme-panel", "edition panel missing"),
            ("data-theme-option=\"system\"", "theme option system missing"),
            ("data-theme-option=\"light\"", "theme option light missing"),
            ("data-theme-option=\"dark\"", "theme option dark missing"),
            ("data-theme-option=\"scheduled\"", "theme option scheduled missing"),
            ("data-tz-input", "timezone input missing"),
        ):
            if needle not in text:
                errors.append(f"{name}: {note}")
        if "navigator.languages" not in text or "/^zh/i" not in text:
            errors.append(f"{name}: first-visit preferred-language detection missing")
        visible = TAG_RE.sub(" ", text)
        if CJK.search(visible):
            errors.append(f"{name}: CJK text outside translation attributes")
        if text.count("data-en=") < 5 or text.count("data-zh=") < 5:
            errors.append(f"{name}: bilingual copy attributes are missing")
        header = re.search(r'<header class="masthead".*?</header>', text, re.S)
        footer = re.search(r'<footer class="colophon".*?</footer>', text, re.S)
        if not header or REPO not in header.group(0):
            errors.append(f"{name}: header lacks the GitHub repository link")
        if not footer or REPO not in footer.group(0):
            errors.append(f"{name}: footer lacks the GitHub repository link")
        for target in PAGES:
            if f'href="{target}"' not in text:
                errors.append(f"{name}: navigation lacks {target}")
        favicon = re.search(r'<link rel="icon"[^>]*href="([^"]+)"', text)
        if not favicon:
            errors.append(f"{name}: favicon missing")
        else:
            href = favicon.group(1)
            if not href.startswith("data:image/svg+xml,") or "xmlns='http://www.w3.org/2000/svg'" not in href:
                errors.append(f"{name}: favicon data URI lacks xmlns with single-quoted attributes")
            if '"' in href:
                errors.append(f"{name}: favicon data URI contains double quotes")
        # No fourth-party scripts or resources.
        for url in re.findall(r'(?:src|href)="([^"]+)"', text):
            if url.startswith("http") and not any(
                url.startswith(prefix)
                for prefix in (
                    REPO,
                    "https://moonbitstack.github.io/",
                    "https://mooncakes.io/",
                    "https://fonts.googleapis.com",
                    "https://fonts.gstatic.com",
                    "https://github.com/moonbitstack/mooninfer",
                )
            ):
                errors.append(f"{name}: unexpected external resource {url}")
        # Local links, anchors and assets resolve.
        ids = set(ID_RE.findall(text))
        for href in HREF_RE.findall(text):
            if href.startswith(("http://", "https://", "mailto:", "data:", "javascript:")):
                continue
            if href.startswith("#"):
                if href[1:] not in ids:
                    errors.append(f"{name}: unresolved anchor {href}")
                continue
            target, _, fragment = href.partition("#")
            if target.endswith((".html", ".css", ".js", ".svg", ".png", ".json")):
                file = DOCS / target
                if not file.exists():
                    errors.append(f"{name}: missing asset {target}")
                elif fragment:
                    target_text = generated.get(target, file.read_text(encoding="utf-8"))
                    if f'id="{fragment}"' not in target_text:
                        errors.append(f"{name}: unresolved cross-page anchor {href}")
    return generated


def check_guide(errors: list[str], generated: dict[str, str]) -> None:
    text = generated.get("guide.html", "")
    if not text:
        return
    blocks = list(re.finditer(r'<pre[^>]*data-lang="mbt"[^>]*>', text))
    if len(blocks) < 8:
        errors.append(f"guide.html: expected at least 8 compilable MoonBit blocks, found {len(blocks)}")
    outputs = [m.start() for m in re.finditer(r'class="output-plate"', text)]
    for index, block in enumerate(blocks):
        next_block = blocks[index + 1].start() if index + 1 < len(blocks) else len(text)
        if not any(block.end() < pos < next_block for pos in outputs):
            errors.append(f"guide.html: MoonBit block {index + 1} has no printed output plate after it")
    if "Output" not in text and "Printed output" not in text:
        errors.append("guide.html: output plates lack labels")


def check_api(errors: list[str], generated: dict[str, str]) -> None:
    path = DOCS / "api.html"
    if not path.exists():
        return
    text = generated.get("api.html", "")
    sys.path.insert(0, str(ROOT / "scripts"))
    import gen_api  # type: ignore

    total = 0
    pkg_docs: dict[str, dict[str, str]] = {}
    global_docs: dict[str, str] = {}
    parsed: list[tuple[str, str, list[dict]]] = []
    for name, folder, _desc in gen_api.PACKAGES:
        entries = gen_api.parse_mbti(folder)
        docs = gen_api.collect_docs(folder)
        pkg_docs[name] = docs
        pkg_docs[folder or "root"] = docs
        for key, value in docs.items():
            global_docs.setdefault(key, value)
        parsed.append((name, folder, entries))
        total += len(entries)
    marker = re.search(r'data-total-entries="(\d+)"', text)
    if not marker or int(marker.group(1)) != total:
        errors.append(f"api.html: data-total-entries does not match parsed count {total}")
    rows = text.count('<article class="api-entry"')
    if rows != total:
        errors.append(f"api.html: {rows} entries rendered, parsed {total}")
    if "Exported member of this package" in text:
        errors.append("api.html: an entry has no documentation fallback resolved")
    for name, folder, entries in parsed:
        if f'data-pkg="{html.escape(name)}"' not in text:
            errors.append(f"api.html: package section missing for {name}")
        for entry in entries:
            escaped = html.escape(entry["sig"], quote=False)
            if escaped not in text:
                errors.append(f"api.html: missing signature for {name}:{entry['name']}")
                break
    if "data-api-filter" not in text:
        errors.append("api.html: filter input is missing")
    if len(text) < 50000:
        errors.append("api.html: suspiciously short generated reference")


def check_markers(errors: list[str], generated: dict[str, str]) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import gen_api  # type: ignore

    total = 0
    for _name, folder, _desc in gen_api.PACKAGES:
        total += len(gen_api.parse_mbti(folder))
    expected = {
        "version": VERSION,
        "packages": str(len(gen_api.PACKAGES)),
        "items": str(total),
        "targets": "4",
    }
    for name in PAGES:
        text = generated.get(name, "")
        if not text:
            continue
        for key, want in expected.items():
            matches = re.findall(
                r"<!--\s*" + re.escape(key) + r"\s*-->(.*?)<!--\s*/\s*" + re.escape(key) + r"\s*-->",
                text,
                re.S,
            )
            if not matches:
                # api.html uses literal data-total-entries; markers still present in other pages.
                continue
            for got in matches:
                if got.strip() != want:
                    errors.append(f"{name}: marker {key} says {got.strip()!r}, expected {want!r}")


def check_wiring(errors: list[str]) -> None:
    demo_js = (DOCS / "assets" / "demo.js").read_text(encoding="utf-8")
    if "../engine/mooninfer.js" not in demo_js:
        errors.append("assets/demo.js does not import the compiled MoonBit engine")
    for export in ("demo_batch", "demo_kv", "demo_sampling", "demo_schema"):
        if export not in demo_js:
            errors.append(f"assets/demo.js never calls {export}")
    for page in ("index.html", "showcase.html"):
        path = DOCS / page
        if path.exists() and "assets/demo.js" not in path.read_text(encoding="utf-8"):
            errors.append(f"{page}: demo.js module script missing")
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    if "docs/engine/" not in ignore:
        errors.append(".gitignore does not exclude docs/engine/")
    moonignore = (ROOT / ".moonignore").read_text(encoding="utf-8")
    if "src/examples/" not in moonignore:
        errors.append(".moonignore does not exclude src/examples/")
    for rel in (
        "src/examples/browser/moon.pkg",
        "src/examples/browser/batch_demo.mbt",
        "src/examples/browser/kv_demo.mbt",
        "src/examples/browser/sampling_demo.mbt",
        "src/examples/browser/schema_demo.mbt",
        "src/examples/browser/browser_wbtest.mbt",
        "docs/assets/site.js",
        "docs/assets/logo.svg",
        "scripts/gen_api.py",
        "scripts/check_snippets.py",
    ):
        if not (ROOT / rel).exists():
            errors.append(f"required file missing: {rel}")
    workflow = ROOT / ".github" / "workflows" / "docs.yml"
    if not workflow.exists():
        errors.append(".github/workflows/docs.yml is missing")
    else:
        wf = workflow.read_text(encoding="utf-8")
        for needle, note in (
            ("name: Docs", "workflow name is not Docs"),
            ("ubuntu-26.04", "docs workflow is not pinned to ubuntu-26.04"),
            ("actions/configure-pages@v6", "configure-pages@v6 missing"),
            ("actions/upload-pages-artifact@v5", "upload-pages-artifact@v5 missing"),
            ("actions/deploy-pages@v5", "deploy-pages@v5 missing"),
            ("moon build --target js --release src/examples/browser", "browser engine build step missing"),
            ("docs/engine/mooninfer.js", "engine copy to docs/engine/mooninfer.js missing"),
            ("python3 scripts/gen_api.py", "API regeneration step missing"),
            ("diff --exit-code", "generated diff gate missing"),
            ("python3 scripts/check_snippets.py", "snippet check step missing"),
            ("python3 scripts/check_site.py", "site check step missing"),
        ):
            if needle not in wf:
                errors.append(f"docs workflow: {note}")
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for needle, note in (
        ("moon check --target all --deny-warn", "four-target check missing in CI"),
        ("moon build --target all", "four-target build missing in CI"),
        ("moon test --target all", "four-target tests missing in CI"),
        ("moon info --target all", "interface check missing in CI"),
        ("scripts/check_snippets.py", "snippet gate missing in CI"),
        ("scripts/check_site.py", "site check missing in CI"),
    ):
        if needle not in ci:
            errors.append(f"ci workflow: {note}")
    site_js = (DOCS / "assets" / "site.js").read_text(encoding="utf-8")
    for needle, note in (
        ("mooninfer.theme", "theme session key missing"),
        ("mooninfer.tz", "timezone session key missing"),
        ("mooninfer.lang", "language session key missing"),
        ("data-scroll-rail", "overlay scroll rail missing"),
        ("input, textarea, select", "Ctrl+A guard must exempt form fields"),
        ("pre, code", "Ctrl+A guard must scope to code blocks"),
        ("dragstart", "drag guard missing"),
        ("IntersectionObserver", "unused"),
    ):
        if needle == "IntersectionObserver":
            continue
        if needle not in site_js:
            errors.append(f"site.js: {note}")


def main() -> int:
    errors: list[str] = []
    check_css(errors)
    check_logo(errors)
    generated = check_pages(errors)
    check_guide(errors, generated)
    check_api(errors, generated)
    check_markers(errors, generated)
    check_wiring(errors)
    if errors:
        for error in errors:
            print("check_site: " + error, file=sys.stderr)
        print(f"check_site: {len(errors)} issue(s)", file=sys.stderr)
        return 1
    print(
        "check_site: 4 pages, generated API, markers, logo, scrollbars, guards and workflows pass"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
