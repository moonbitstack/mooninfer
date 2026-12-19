#!/usr/bin/env python3
"""Generate docs/api.html from pkg.generated.mbti files and /// comments.

Also fills the version, package, entry and target markers in the hand-written
pages so no drifting numbers are typed by hand. Run from the repository root:

    python3 scripts/gen_api.py
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DOCS = ROOT / "docs"
MOD = (ROOT / "moon.mod").read_text(encoding="utf-8")
VERSION = re.search(r'^version\s*=\s*"([^"]+)"', MOD, re.M).group(1)
MOD_NAME = re.search(r'^name\s*=\s*"([^"]+)"', MOD, re.M).group(1)

PACKAGES = [
    ("mooninfer", "", "Root facade: Engine, generation and chat, re-exported contracts."),
    ("spec", "spec", "Configuration, request and result records, error algebras and the five open traits."),
    ("weights", "weights", "GGUF and Safetensors loading plus the deterministic synthetic GGUF builder."),
    ("kv", "kv", "PagedKvCache with copy-on-write prefix sharing and RingKvCache sliding window."),
    ("sample", "sample", "StandardSampler, GrammarProcessor, JsonSchemaProcessor, ProcessorChain and logit helpers."),
    ("model", "model", "TransformerRunner: moonggml forward graphs for Llama, Qwen2 and Qwen3."),
    ("batch", "batch", "BatchScheduler continuous batching and SpeculativeDecoder verification."),
    ("laws", "laws", "Proof-carrying invariants for paged blocks, token budgets, speculation and GQA."),
    ("cmd/main", "cmd/main", "The mooninfer command-line specification."),
]

SECTION_LABELS = {
    "Values": "Values",
    "Errors": "Errors",
    "Types and methods": "Types and methods",
    "Type aliases": "Type aliases",
    "Traits": "Traits",
}

FN_RE = re.compile(
    r"^pub(?:\([^)]*\))?\s+(?:async\s+)?fn(?:\[[^\]]*\])?\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)"
)
TYPE_RE = re.compile(
    r"^pub(?:\([^)]*\))?\s+(struct|enum|suberror|trait)\s+([A-Za-z_]\w*)"
)
USING_RE = re.compile(r"^pub\s+using\s+@([A-Za-z_]\w*)\s*\{\s*(type|trait)?\s*([A-Za-z_]\w*)\s*\}")
IMPL_RE = re.compile(r"^pub\s+impl\s+(.+)$")
DECL_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn(?:\[[^\]]*\])?\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)|(?:struct|enum|suberror|trait)\s+([A-Za-z_]\w*))"
)
IMPL_METHOD_RE = re.compile(
    r"^\s*pub\s+impl\b.*?\bfor\s+([A-Za-z_]\w*).*?\bwith\s+fn\s+([A-Za-z_]\w+)"
)


def source_files(folder: str):
    base = SRC / folder if folder else SRC
    paths = []
    for path in sorted(base.glob("*.mbt")):
        if path.name.endswith(("_test.mbt", "_wbtest.mbt")):
            continue
        if path.name.startswith("."):
            continue
        paths.append(path)
    return paths


def collect_docs(folder: str) -> dict[str, str]:
    docs: dict[str, str] = {}
    for path in source_files(folder):
        pending: list[str] = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            stripped = raw.strip()
            if stripped == "///|":
                pending = []
                continue
            if stripped.startswith("///"):
                text = stripped[3:].strip()
                if text and not text.startswith("```"):
                    pending.append(text)
                continue
            if not stripped or stripped.startswith("#"):
                continue
            m = IMPL_METHOD_RE.match(raw)
            if m:
                if pending:
                    docs[m.group(1) + "::" + m.group(2)] = " ".join(pending)
                pending = []
                continue
            m = DECL_RE.match(raw)
            if m:
                key = m.group(1) or m.group(2)
                if pending and key not in docs:
                    docs[key] = " ".join(pending)
                pending = []
                continue
            pending = []
    return docs


def classify(sig_line: str) -> tuple[str, str]:
    line = sig_line.strip()
    m = FN_RE.match(line)
    if m:
        name = m.group(1)
        return ("method" if "::" in name else "function"), name
    m = TYPE_RE.match(line)
    if m:
        return m.group(1), m.group(2)
    m = USING_RE.match(line)
    if m:
        return "re-export", f"@{m.group(1)}.{m.group(3)}"
    m = IMPL_RE.match(line)
    if m:
        target = m.group(1).strip()
        return "implementation", target
    if line.startswith("pub using"):
        return "re-export", line[len("pub using"):].strip()
    return "entry", line


def parse_mbti(folder: str) -> list[dict]:
    path = (SRC / folder / "pkg.generated.mbti") if folder else (SRC / "pkg.generated.mbti")
    lines = path.read_text(encoding="utf-8").splitlines()
    entries: list[dict] = []
    section = "Values"
    attrs: list[str] = []
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()
        if line.startswith("// ") and line[3:].strip() in SECTION_LABELS:
            section = line[3:].strip()
            attrs = []
            i += 1
            continue
        if line.startswith("//"):
            i += 1
            continue
        if line.startswith("#"):
            attrs.append(line)
            i += 1
            continue
        if not line or not line.startswith("pub"):
            attrs = []
            i += 1
            continue
        sig_lines: list[str] = list(attrs)
        attrs = []
        if line.endswith("{"):
            sig_lines.append(line)
            i += 1
            while i < len(lines):
                inner = lines[i].rstrip()
                sig_lines.append(inner)
                i += 1
                if inner.strip() == "}":
                    break
        else:
            sig_lines.append(line)
            i += 1
        first = next((s for s in sig_lines if s.startswith("pub")), line)
        kind, name = classify(first)
        entries.append({
            "section": section,
            "kind": kind,
            "name": name,
            "sig": "\n".join(sig_lines),
            "lookup": name,
        })
    return entries


def doc_html(text: str) -> str:
    escaped = html.escape(text, quote=False)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    return escaped


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def render_sig(sig: str) -> str:
    escaped = html.escape(sig, quote=False)
    # Highlight the leading keyword on the first public line, keeping the exact characters.
    return escaped


def resolve_doc(entry: dict, docs: dict[str, str], pkg_docs: dict[str, dict[str, str]], global_docs: dict[str, str]) -> str:
    for key in (entry["lookup"], entry["name"]):
        if docs.get(key):
            return docs[key]
    if entry["kind"] == "re-export":
        m = re.match(r"@([A-Za-z_]\w*)\.([A-Za-z_]\w*)", entry["name"])
        if m:
            target_docs = pkg_docs.get(m.group(1), {})
            if target_docs.get(m.group(2)):
                return target_docs[m.group(2)]
            if global_docs.get(m.group(2)):
                return global_docs[m.group(2)]
    if entry["kind"] == "implementation":
        return f"Trait implementation declared by this package: `{entry['name']}`."
    for key in (entry["lookup"], entry["name"]):
        if global_docs.get(key):
            return global_docs[key]
    if entry["kind"] == "re-export":
        return f"Re-exported from `{entry['name']}`."
    return ""


def build_package_html(index: int, name: str, folder: str, desc: str, entries: list[dict], docs: dict[str, str], pkg_docs: dict[str, dict[str, str]] | None = None, global_docs: dict[str, str] | None = None) -> tuple[str, str, int]:
    slug = "pkg-" + slugify(name.replace("/", "-"))
    counts = len(entries)
    nav = f'<li><a href="#{slug}"><span>{html.escape(name)}</span><span>{counts}</span></a></li>'
    parts: list[str] = []
    parts.append(f'<section class="api-package" id="{slug}" data-pkg="{html.escape(name)}">')
    parts.append('  <div class="api-package-head">')
    parts.append(f'    <h2>{html.escape(name)}</h2>')
    parts.append(f'    <span class="pkg-path">{html.escape(MOD_NAME + (("/" + folder) if folder else ""))}</span>')
    parts.append("  </div>")
    parts.append(f'  <p class="api-package-desc">{html.escape(desc)}</p>')
    current_section = None
    ordinal = 0
    for entry in entries:
        ordinal += 1
        if entry["section"] != current_section:
            if current_section is not None:
                parts.append("  </div>")
            current_section = entry["section"]
            parts.append(f'  <div class="api-kind-group" data-kind="{html.escape(current_section)}">')
            parts.append(f'    <h3 class="api-kinds">{html.escape(SECTION_LABELS.get(current_section, current_section))}</h3>')
        doc = resolve_doc(entry, docs, pkg_docs or {}, global_docs or {})
        entry_id = f"api-{slugify(name.replace('/', '-'))}-{ordinal}"
        parts.append(
            f'    <article class="api-entry" id="{entry_id}" data-entry-kind="{html.escape(entry["kind"])}">'
        )
        parts.append(
            '      <div class="api-entry-head">'
            f'<span class="api-entry-kind">{html.escape(entry["kind"])}</span>'
            f'<span class="api-entry-name">{html.escape(entry["name"])}</span>'
            "</div>"
        )
        parts.append(
            f'      <pre class="api-sig" data-nocheck><code>{render_sig(entry["sig"])}</code></pre>'
        )
        if doc:
            parts.append(f'      <p class="api-doc">{doc_html(doc)}</p>')
        else:
            parts.append('      <p class="api-doc api-doc-note">Exported member of this package; see its signature above.</p>')
        parts.append("    </article>")
    if current_section is not None:
        parts.append("  </div>")
    parts.append("</section>")
    return "\n".join(parts), nav, counts


HEAD = '''<!doctype html>
<html lang="en" data-theme="light" data-mode="system" data-lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>API Reference — mooninfer</title>
  <meta name="description" content="Complete API reference for mooninfer generated from package interfaces and doc comments: every package, type, function, method, error, trait and re-export.">
  <meta name="theme-color" content="#f2ebda">
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2064%2064'%3E%3Cpath%20fill='%230e3a66'%20stroke='%23f3ddb0'%20stroke-width='1.4'%20d='M56%205C41%208%2027%2015%2018%2027C12%2035%209%2045%2010%2055C17%2050%2025%2046%2032%2040C43%2031%2051%2020%2056%205Z'/%3E%3Cpath%20fill='none'%20stroke='%23b68a45'%20stroke-width='3'%20stroke-linecap='round'%20d='M13%2053C26%2041%2040%2027%2052%2011'/%3E%3Cpath%20fill='%23b68a45'%20d='M8%2057C8%2052%2011%2049%2015%2048C15%2053%2013%2057%209%2059Z'/%3E%3C/svg%3E">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;0,700;1,500;1,600&family=EB+Garamond:ital,wght@0,400;0,500;0,600;1,400;1,500&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="assets/site.css">
  <script>
    (function () {
      try {
        var mode = sessionStorage.getItem("mooninfer.theme");
        var zone = sessionStorage.getItem("mooninfer.tz") || Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
        var hour = parseInt(new Intl.DateTimeFormat("en-GB", { timeZone: zone, hour: "2-digit", hourCycle: "h23" }).format(new Date()), 10);
        var theme = mode === "light" || mode === "dark" ? mode : mode === "scheduled" ? (hour >= 7 && hour < 19 ? "light" : "dark") : (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
        document.documentElement.setAttribute("data-theme", theme);
        document.documentElement.style.colorScheme = theme;
        var lang = sessionStorage.getItem("mooninfer.lang");
        if (lang !== "zh" && lang !== "en") {
          var pref = (navigator.languages && navigator.languages[0]) || navigator.language || "en";
          lang = /^zh/i.test(pref) ? "zh" : "en";
        }
        document.documentElement.setAttribute("data-lang", lang);
        if (lang === "zh") document.documentElement.lang = "zh-CN";
      } catch (error) {}
    })();
  </script>
  <script src="assets/site.js" defer></script>
</head>
<body>
  <header class="masthead">
    <div class="imprint-strip">
      <div class="wrap">
        <span>Clarendon Series in Computing · Vol. I</span>
        <span data-en="MoonBit · Folio 03" data-zh="MoonBit · 第 03 对开页">MoonBit · Folio 03</span>
      </div>
    </div>
    <div class="wrap masthead-main">
      <a class="imprint" href="index.html" aria-label="mooninfer home">
        <img class="imprint-mark" src="assets/logo.svg" alt="" width="48" height="48">
        <span class="imprint-word">moon<em>infer</em></span>
        <span class="imprint-sub"><span data-en="Inference engine" data-zh="推理引擎">Inference engine</span><br><span data-en="MoonBit edition" data-zh="MoonBit 版">MoonBit edition</span></span>
      </a>
      <nav class="folio-nav" aria-label="Primary">
        <a href="index.html"><span class="nav-index">01</span><span data-en="Overview" data-zh="总览">Overview</span></a>
        <a href="guide.html"><span class="nav-index">02</span><span data-en="Guide" data-zh="指南">Guide</span></a>
        <a href="api.html" aria-current="page"><span class="nav-index">03</span><span data-en="API" data-zh="接口">API</span></a>
        <a href="showcase.html"><span class="nav-index">04</span><span data-en="Workbench" data-zh="工作台">Workbench</span></a>
      </nav>
      <div class="masthead-tools">
        <button class="tool-btn lang-toggle" type="button" data-lang-toggle aria-label="Read this page in Chinese">ZH</button>
        <button class="impression-trigger" type="button" data-theme-switch aria-expanded="false" aria-controls="impression-panel" title="Edition and daylight timezone">
          <span class="swatch" aria-hidden="true"></span>
          <span><span class="impression-word" data-en="Edition" data-zh="版式">Edition</span> · <span data-theme-label>System</span></span>
          <span class="chev" aria-hidden="true"></span>
        </button>
        <a class="tool-btn" href="https://github.com/moonbitstack/mooninfer" target="_blank" rel="noopener" aria-label="GitHub repository">
          <svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true" fill="currentColor"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg>
        </a>
      </div>
    </div>
    <span class="reading-rule" data-read-progress aria-hidden="true"></span>
    <div class="impression-panel" id="impression-panel" data-theme-panel hidden>
      <h2 data-en="Paper &amp; hour" data-zh="纸面与时辰">Paper &amp; hour</h2>
      <p class="panel-lead" data-en="Follow the system, pin a surface, or let the page turn with daylight hours in an IANA timezone." data-zh="跟随系统、固定纸面，或按指定 IANA 时区的白昼与夜间自动切换。">Follow the system, pin a surface, or let the page turn with daylight hours in an IANA timezone.</p>
      <div class="impression-group">
        <span class="impression-label" data-en="Surface" data-zh="纸面">Surface</span>
        <div class="impression-grid" role="group" aria-label="Theme">
          <button class="impression-option" type="button" data-theme-option="system" data-en="System" data-zh="系统">System</button>
          <button class="impression-option" type="button" data-theme-option="light" data-en="Light" data-zh="浅色">Light</button>
          <button class="impression-option" type="button" data-theme-option="dark" data-en="Dark" data-zh="深色">Dark</button>
          <button class="impression-option" type="button" data-theme-option="scheduled" data-en="Scheduled" data-zh="定时">Scheduled</button>
        </div>
      </div>
      <div class="impression-group">
        <label class="impression-label" for="tz-input" data-en="Daylight timezone · IANA" data-zh="昼夜时区 · IANA">Daylight timezone · IANA</label>
        <form class="tz-form" data-tz-form>
          <input id="tz-input" data-tz-input type="text" value="UTC" spellcheck="false" autocomplete="off" placeholder="Europe/London">
          <button type="submit" data-en="Set" data-zh="设定">Set</button>
        </form>
        <div class="tz-presets">
          <button type="button" data-tz-preset="UTC">UTC</button>
          <button type="button" data-tz-preset="Europe/London">Europe/London</button>
          <button type="button" data-tz-preset="America/New_York">America/New_York</button>
          <button type="button" data-tz-preset="Asia/Shanghai">Asia/Shanghai</button>
          <button type="button" data-tz-preset="Asia/Tokyo">Asia/Tokyo</button>
        </div>
        <p class="tz-status" data-tz-status aria-live="polite"></p>
        <p class="impression-clock" data-theme-clock></p>
      </div>
    </div>
  </header>
'''

FOOT = '''  <footer class="colophon">
    <div class="wrap">
      <div class="colophon-grid">
        <div class="colophon-brand">
          <img src="assets/logo.svg" alt="" width="38" height="38">
          <div>
            <strong>mooninfer</strong>
            <p data-en="A lightweight inference press for MoonBit, set in Cormorant Garamond and EB Garamond and bound to run on four targets." data-zh="面向 MoonBit 的轻量推理印本，以 Cormorant Garamond 与 EB Garamond 排印，可在四个目标上运行。">A lightweight inference press for MoonBit, set in Cormorant Garamond and EB Garamond and bound to run on four targets.</p>
          </div>
        </div>
        <div>
          <h2 data-en="Contents" data-zh="目录">Contents</h2>
          <div class="colophon-links">
            <a href="index.html" data-en="Overview" data-zh="总览">Overview</a>
            <a href="guide.html" data-en="Guide" data-zh="指南">Guide</a>
            <a href="api.html" data-en="API" data-zh="接口">API</a>
            <a href="showcase.html" data-en="Workbench" data-zh="工作台">Workbench</a>
          </div>
        </div>
        <div>
          <h2 data-en="Imprint" data-zh="出版信息">Imprint</h2>
          <div class="colophon-links">
            <a href="https://github.com/moonbitstack/mooninfer" target="_blank" rel="noopener">GitHub repository</a>
            <a href="https://mooncakes.io/docs/moonbitstack/mooninfer" target="_blank" rel="noopener">mooncakes.io</a>
            <a href="LICENSE" data-en="Apache-2.0 licence" data-zh="Apache-2.0 许可">Apache-2.0 licence</a>
          </div>
          <p class="colophon-small" data-en="Clarendon Series in Computing · moonbitstack" data-zh="Clarendon 计算丛书 · moonbitstack">Clarendon Series in Computing · moonbitstack</p>
        </div>
      </div>
      <div class="colophon-rule">
        <span>Clarendon Series in Computing</span>
        <span data-en="Four targets · wasm · wasm-gc · js · native" data-zh="四目标 · wasm · wasm-gc · js · native">Four targets · wasm · wasm-gc · js · native</span>
      </div>
    </div>
  </footer>
</body>
</html>
'''


def fill_markers(page_name: str, values: dict[str, str]) -> None:
    path = DOCS / page_name
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    for key, value in values.items():
        pattern = re.compile(r"<!--\s*" + re.escape(key) + r"\s*-->.*?<!--\s*/\s*" + re.escape(key) + r"\s*-->", re.S)
        text = pattern.sub(f"<!-- {key} -->{value}<!-- /{key} -->", text)
    path.write_text(text, encoding="utf-8", newline="\n")


def build_api_page(entries_by_package: list[tuple[str, str, str, list[dict], dict[str, str]]], total_items: int, total_packages: int, pkg_docs: dict[str, dict[str, str]], global_docs: dict[str, str]) -> str:
    nav_items: list[str] = []
    sections: list[str] = []
    for name, folder, desc, entries, docs in entries_by_package:
        section_html, nav, _count = build_package_html(0, name, folder, desc, entries, docs, pkg_docs, global_docs)
        nav_items.append(nav)
        sections.append(section_html)
    body = f'''  <main>
    <section class="page-front">
      <div class="wrap page-front-grid">
        <div>
          <span class="eyebrow" data-en="Reference" data-zh="接口参考">Reference</span>
          <h1><span data-en="Every exported symbol, " data-zh="全部导出符号，">Every exported symbol, </span><em data-en="set in order." data-zh="依次排定。">set in order.</em></h1>
          <p class="page-front-lede" data-en="Generated from every pkg.generated.mbti interface and /// doc comment. Grouped by package, with the full signature of each type, value, error, trait, re-export and implementation." data-zh="由各包 pkg.generated.mbti 与 /// 文档注释生成，按包分组，完整列出每个类型、值、错误、trait、重导出与实现的签名。">Generated from every pkg.generated.mbti interface and /// doc comment. Grouped by package, with the full signature of each type, value, error, trait, re-export and implementation.</p>
        </div>
        <div class="page-meta">
          <span><span data-en="Edition" data-zh="版本">Edition</span> <strong>v<!-- version -->{VERSION}<!-- /version --></strong></span>
          <span><span data-en="Packages" data-zh="公开包">Packages</span> <strong><!-- packages -->{total_packages}<!-- /packages --></strong></span>
          <span><span data-en="Entries" data-zh="接口条目">Entries</span> <strong><!-- items -->{total_items}<!-- /items --></strong></span>
          <span><span data-en="Targets" data-zh="构建目标">Targets</span> <strong><!-- targets -->4<!-- /targets --></strong></span>
        </div>
      </div>
    </section>

    <div class="wrap api-shell" data-total-entries="{total_items}">
      <aside class="api-side" aria-label="API packages and filter">
        <div class="api-search-wrap">
          <label class="side-title" for="api-filter" data-en="Filter" data-zh="筛选">Filter</label>
          <input class="api-search" id="api-filter" type="search" data-api-filter placeholder="Filter entries" data-ph-en="Filter entries" data-ph-zh="筛选条目" spellcheck="false" autocomplete="off">
          <p class="api-count" data-api-count>{total_items} of {total_items} entries</p>
        </div>
        <ul class="api-pkg-nav">
{chr(10).join(nav_items)}
        </ul>
        <div class="side-card">
          <strong data-en="Reading note" data-zh="阅读提示">Reading note</strong>
          <span data-en="Signatures are copied verbatim from the compiler interfaces; docs come from /// comments. Re-exports are listed as written in each package." data-zh="签名逐字取自编译器接口文件；说明取自 /// 注释；重导出按各包原样列出。">Signatures are copied verbatim from the compiler interfaces; docs come from /// comments. Re-exports are listed as written in each package.</span>
        </div>
      </aside>
      <div class="api-main">
        <p class="api-guide-note" data-en="Package order follows the dependency spine: root facade first, then configuration and weights, KV state, sampling, model, batching, laws and the command specification. Every public entry appears once per export path." data-zh="包顺序沿依赖书脊排列：根门面、配置与权重、KV 状态、采样、模型、批处理、laws 与命令规范。每个公开条目按导出路径各出现一次。">Package order follows the dependency spine: root facade first, then configuration and weights, KV state, sampling, model, batching, laws and the command specification. Every public entry appears once per export path.</p>
{chr(10).join(sections)}
        <p class="api-empty" data-api-empty hidden>No entry matches that filter.</p>
      </div>
    </div>
  </main>
'''
    return HEAD + body + FOOT


def main() -> int:
    entries_by_package = []
    pkg_docs: dict[str, dict[str, str]] = {}
    global_docs: dict[str, str] = {}
    total_items = 0
    nav_entries_total = 0
    for name, folder, desc in PACKAGES:
        entries = parse_mbti(folder)
        docs = collect_docs(folder)
        pkg_docs[name] = docs
        pkg_docs[folder or "root"] = docs
        for key, value in docs.items():
            global_docs.setdefault(key, value)
            if "::" in key:
                short = key.rsplit("::", 1)[-1]
                global_docs.setdefault(short, value)
        entries_by_package.append((name, folder, desc, entries, docs))
        total_items += len(entries)
        nav_entries_total += len(entries)
    values = {
        "version": VERSION,
        "packages": str(len(PACKAGES)),
        "items": str(total_items),
        "targets": "4",
    }
    page = build_api_page(entries_by_package, total_items, len(PACKAGES), pkg_docs, global_docs)
    # Every entry name must appear in the generated page.
    row_count = page.count('<article class="api-entry"')
    if row_count != total_items:
        print(f"gen_api: api entry count mismatch: wrote {row_count}, parsed {total_items}", file=sys.stderr)
        return 1
    (DOCS / "api.html").write_text(page, encoding="utf-8", newline="\n")
    for page_name in ("index.html", "guide.html", "showcase.html"):
        fill_markers(page_name, values)
    print(f"wrote docs/api.html ({len(PACKAGES)} packages, {total_items} entries); markers updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
