/* Site chrome: edition states (system / light / dark / scheduled + IANA timezone),
   bilingual reading, overlay folio scrollbar, copy guards, code setting, API filter. */
(function () {
  "use strict";

  const root = document.documentElement;
  const THEME_KEY = "mooninfer.theme";
  const TZ_KEY = "mooninfer.tz";
  const LANG_KEY = "mooninfer.lang";
  const MODES = ["system", "light", "dark", "scheduled"];
  const media = window.matchMedia("(prefers-color-scheme: dark)");

  function read(key) {
    try {
      return window.sessionStorage.getItem(key);
    } catch (_) {
      return null;
    }
  }

  function write(key, value) {
    try {
      window.sessionStorage.setItem(key, value);
    } catch (_) {
      /* Storage can be blocked in private windows; the page still works. */
    }
  }

  function validZone(zone) {
    try {
      new Intl.DateTimeFormat("en-GB", { timeZone: zone }).format(new Date());
      return true;
    } catch (_) {
      return false;
    }
  }

  let mode = read(THEME_KEY);
  if (!MODES.includes(mode)) mode = "system";
  let zone = read(TZ_KEY);
  if (!zone || !validZone(zone)) {
    try {
      zone = Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
    } catch (_) {
      zone = "UTC";
    }
  }

  function hourInZone(now) {
    try {
      const parts = new Intl.DateTimeFormat("en-GB", {
        timeZone: zone,
        hour: "2-digit",
        hourCycle: "h23",
      }).formatToParts(now);
      const hourPart = parts.find(function (part) {
        return part.type === "hour";
      });
      return hourPart ? parseInt(hourPart.value, 10) : now.getHours();
    } catch (_) {
      return now.getHours();
    }
  }

  function resolveTheme() {
    if (mode === "light" || mode === "dark") return mode;
    if (mode === "scheduled") {
      const hour = hourInZone(new Date());
      return hour >= 7 && hour < 19 ? "light" : "dark";
    }
    return media.matches ? "dark" : "light";
  }

  /* ── Language ── */

  function language() {
    return root.getAttribute("data-lang") === "zh" ? "zh" : "en";
  }

  function applyLanguage() {
    const lang = language();
    document.querySelectorAll("[data-en][data-zh]").forEach(function (node) {
      node.textContent = node.getAttribute("data-" + lang);
    });
    document.querySelectorAll("[data-aria-en][data-aria-zh]").forEach(function (node) {
      node.setAttribute("aria-label", node.getAttribute("data-aria-" + lang));
    });
    document.querySelectorAll("[data-ph-en][data-ph-zh]").forEach(function (node) {
      node.setAttribute("placeholder", node.getAttribute("data-ph-" + lang));
    });
    document.querySelectorAll("[data-title-en][data-title-zh]").forEach(function (node) {
      node.textContent = node.getAttribute("data-title-" + lang);
    });
    root.lang = lang === "zh" ? "zh-CN" : "en";
    const toggle = document.querySelector("[data-lang-toggle]");
    if (toggle) {
      toggle.textContent = lang === "zh" ? "EN" : "ZH";
      toggle.setAttribute("aria-label", lang === "zh" ? "Read this page in English" : "Read this page in Chinese");
    }
    paintThemeControls();
    document.dispatchEvent(new CustomEvent("mooninfer:lang", { detail: { lang: lang } }));
  }

  const langToggle = document.querySelector("[data-lang-toggle]");
  if (langToggle) {
    langToggle.addEventListener("click", function () {
      const next = language() === "zh" ? "en" : "zh";
      root.setAttribute("data-lang", next);
      write(LANG_KEY, next);
      applyLanguage();
    });
  }

  /* ── Theme panel ── */

  const modeButtons = Array.from(document.querySelectorAll("[data-theme-option]"));
  const tzForm = document.querySelector("[data-tz-form]");
  const tzInput = document.querySelector("[data-tz-input]");
  const tzStatus = document.querySelector("[data-tz-status]");
  const modeLabel = document.querySelector("[data-theme-label]");
  const modeSwitch = document.querySelector("[data-theme-switch]");
  const modePanel = document.querySelector("[data-theme-panel]");
  const clockNote = document.querySelector("[data-theme-clock]");

  const LABELS = {
    system: { en: "System", zh: "跟随系统" },
    light: { en: "Light", zh: "浅色" },
    dark: { en: "Dark", zh: "深色" },
    scheduled: { en: "Scheduled", zh: "昼夜间" },
  };

  function paintThemeControls() {
    const lang = language();
    modeButtons.forEach(function (button) {
      const active = button.getAttribute("data-theme-option") === mode;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", active ? "true" : "false");
    });
    if (modeLabel) modeLabel.textContent = LABELS[mode][lang];
    if (tzInput) tzInput.value = zone;
    document.querySelectorAll("[data-tz-preset]").forEach(function (button) {
      button.classList.toggle("is-active", button.getAttribute("data-tz-preset") === zone);
    });
    if (clockNote) {
      const now = new Date();
      const hour = hourInZone(now);
      let text;
      try {
        text = now.toLocaleTimeString("en-GB", {
          timeZone: zone,
          hour: "2-digit",
          minute: "2-digit",
          hourCycle: "h23",
        });
      } catch (_) {
        text = "00:00";
      }
      const day = hour >= 7 && hour < 19;
      clockNote.textContent =
        lang === "zh"
          ? text + " · " + zone + " · " + (day ? "白昼时段" : "夜间时段")
          : text + " in " + zone + " · " + (day ? "daylight hours" : "night hours");
    }
  }

  function applyTheme() {
    const resolved = resolveTheme();
    root.setAttribute("data-theme", resolved);
    root.setAttribute("data-mode", mode);
    root.style.colorScheme = resolved;
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", resolved === "dark" ? "#081426" : "#f2ebda");
    paintThemeControls();
  }

  modeButtons.forEach(function (button) {
    button.addEventListener("click", function () {
      const next = button.getAttribute("data-theme-option");
      if (!MODES.includes(next)) return;
      mode = next;
      write(THEME_KEY, mode);
      applyTheme();
    });
  });

  function setZone(next) {
    const clean = String(next || "").trim();
    if (!clean) {
      if (tzStatus) {
        tzStatus.textContent =
          language() === "zh"
            ? "请输入 IANA 时区名称，例如 Europe/London。"
            : "Enter an IANA name such as Europe/London.";
      }
      return false;
    }
    if (!validZone(clean)) {
      if (tzStatus) {
        tzStatus.textContent =
          language() === "zh"
            ? "未知的 IANA 时区：" + clean
            : "Unknown IANA timezone: " + clean;
      }
      return false;
    }
    zone = clean;
    write(TZ_KEY, zone);
    if (tzStatus) {
      tzStatus.textContent =
        language() === "zh" ? "时区已设为 " + zone + "。" : "Timezone set to " + zone + ".";
    }
    applyTheme();
    return true;
  }

  if (tzForm) {
    tzForm.addEventListener("submit", function (event) {
      event.preventDefault();
      setZone(tzInput ? tzInput.value : zone);
    });
  }
  document.querySelectorAll("[data-tz-preset]").forEach(function (button) {
    button.addEventListener("click", function () {
      setZone(button.getAttribute("data-tz-preset"));
    });
  });

  if (modeSwitch && modePanel) {
    const setOpen = function (open) {
      modeSwitch.setAttribute("aria-expanded", open ? "true" : "false");
      modePanel.hidden = !open;
    };
    modeSwitch.addEventListener("click", function (event) {
      event.stopPropagation();
      setOpen(modePanel.hidden);
    });
    document.addEventListener("click", function (event) {
      if (modePanel.hidden) return;
      if (event.target.closest("[data-theme-panel]") || event.target.closest("[data-theme-switch]")) return;
      setOpen(false);
    });
    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && !modePanel.hidden) {
        setOpen(false);
        modeSwitch.focus();
      }
    });
  }

  /* ── Overlay folio scroll rail ── */

  function makeRail() {
    let rail = document.querySelector("[data-scroll-rail]");
    if (rail) return rail;
    rail = document.createElement("div");
    rail.className = "folio-rail";
    rail.setAttribute("data-scroll-rail", "");
    rail.setAttribute("aria-hidden", "true");
    const thumb = document.createElement("div");
    thumb.className = "folio-rail-thumb";
    thumb.setAttribute("data-scroll-thumb", "");
    rail.appendChild(thumb);
    document.body.appendChild(rail);
    return rail;
  }

  const rail = makeRail();
  const thumb = rail.querySelector("[data-scroll-thumb]");

  function railMetrics() {
    const doc = document.documentElement;
    const total = Math.max(1, doc.scrollHeight - window.innerHeight);
    const track = rail.clientHeight;
    const height = Math.max(42, Math.round(track * Math.min(1, window.innerHeight / doc.scrollHeight)));
    return { total: total, track: track, height: height, maxTop: Math.max(1, track - height) };
  }

  let railTicking = false;
  function paintRail() {
    railTicking = false;
    const doc = document.documentElement;
    const y = window.scrollY;
    const max = Math.max(1, doc.scrollHeight - window.innerHeight);
    const progress = Math.min(1, Math.max(0, y / max));
    root.style.setProperty("--read-progress", String(progress));
    root.classList.toggle("at-top", y <= 2);
    if (thumb) {
      const m = railMetrics();
      thumb.style.height = m.height + "px";
      thumb.style.transform = "translateY(" + Math.round(progress * m.maxTop) + "px)";
    }
    updateToc(y);
  }

  function requestRail() {
    if (!railTicking) {
      railTicking = true;
      window.requestAnimationFrame(paintRail);
    }
  }

  let drag = null;
  rail.addEventListener("pointerdown", function (event) {
    const m = railMetrics();
    const rect = rail.getBoundingClientRect();
    const onThumb = event.target === thumb;
    if (!onThumb) {
      const y = Math.min(1, Math.max(0, (event.clientY - rect.top) / m.track));
      window.scrollTo(0, y * m.total);
    }
    const startTop = onThumb ? thumb.getBoundingClientRect().top - rect.top : parseFloat((thumb.style.transform || "0").replace(/[^0-9.-]/g, "")) || 0;
    drag = { startY: event.clientY, startTop: startTop, metrics: railMetrics() };
    rail.classList.add("is-dragging");
    if (rail.setPointerCapture) {
      try {
        rail.setPointerCapture(event.pointerId);
      } catch (_) {
        /* Synthetic pointers may not be capturable. */
      }
    }
    event.preventDefault();
  });
  rail.addEventListener("pointermove", function (event) {
    if (!drag) return;
    const dy = event.clientY - drag.startY;
    const ratio = drag.metrics.track >= drag.metrics.height
      ? Math.min(1, Math.max(0, (drag.startTop + dy) / drag.metrics.maxTop))
      : 0;
    window.scrollTo(0, ratio * drag.metrics.total);
  });
  function endDrag() {
    drag = null;
    rail.classList.remove("is-dragging");
  }
  rail.addEventListener("pointerup", endDrag);
  rail.addEventListener("pointercancel", endDrag);

  /* ── Guide contents spy ── */

  const tocLinks = Array.from(document.querySelectorAll(".side-list a[href^='#']"))
    .map(function (link) {
      return { link: link, section: document.getElementById(link.getAttribute("href").slice(1)) };
    })
    .filter(function (item) {
      return item.section;
    });

  function updateToc(y) {
    if (!tocLinks.length) return;
    let current = tocLinks[0];
    for (const item of tocLinks) {
      if (item.section.getBoundingClientRect().top <= 168) current = item;
    }
    tocLinks.forEach(function (item) {
      const active = item === current;
      item.link.classList.toggle("is-current", active);
      if (active) item.link.setAttribute("aria-current", "location");
      else item.link.removeAttribute("aria-current");
    });
  }

  window.addEventListener("scroll", requestRail, { passive: true });
  window.addEventListener("resize", requestRail);
  window.addEventListener("load", requestRail);

  /* ── Reading guards: non-interactive areas cannot be selected, dragged or Ctrl+A'd ── */

  document.addEventListener("dragstart", function (event) {
    if (event.target && event.target.closest && event.target.closest("img, svg, canvas, a")) {
      event.preventDefault();
    }
  });

  document.addEventListener("keydown", function (event) {
    const isSelectAll = (event.ctrlKey || event.metaKey) && !event.altKey && String(event.key).toLowerCase() === "a";
    if (!isSelectAll) return;
    const target = event.target;
    if (target && target.closest && target.closest("input, textarea, select, [contenteditable='true']")) return;
    const selection = window.getSelection();
    const anchor = selection && selection.anchorNode;
    const anchorElement = anchor && (anchor.nodeType === 1 ? anchor : anchor.parentElement);
    const block =
      (target && target.closest && target.closest("pre, code")) ||
      (anchorElement && anchorElement.closest && anchorElement.closest("pre, code"));
    if (block) {
      event.preventDefault();
      const range = document.createRange();
      range.selectNodeContents(block);
      if (selection) {
        selection.removeAllRanges();
        selection.addRange(range);
      }
      return;
    }
    event.preventDefault();
  });

  /* ── Code plates: token colouring and indentation rules ── */

  const TOKEN_RULES = [
    ["com", /^\/\/[^\n]*/],
    ["str", /^(?:"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')/],
    ["kw", /^(?:pub|priv|fn|let|mut|test|if|else|match|for|in|while|return|raise|catch|try|async|struct|enum|suberror|trait|impl|type|guard|break|continue|loop|const|extern|true|false)\b/],
    ["mod", /^@[A-Za-z_][A-Za-z0-9_]*/],
    ["attr", /^#[A-Za-z_][A-Za-z0-9_]*/],
    ["typ", /^[A-Z][A-Za-z0-9_]*\b/],
    ["num", /^\d[\d_]*(?:\.\d+)?(?:[UL])?\b/],
    ["fn", /^[a-z_][A-Za-z0-9_]*(?=\s*\()/],
    ["op", /^(?:\|>|->|=>|<>|==|!=|<=|>=|&&|\|\||[=+\-*\/%<>!&|^~]+)/],
  ];

  function escapeCode(value) {
    return value.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function highlightMoonBitLine(line) {
    let out = "";
    let rest = line;
    const lead = rest.match(/^[ \t]*/)[0];
    rest = rest.slice(lead.length);
    const guides = Math.floor(lead.length / 2);
    for (let i = 0; i < guides; i += 1) out += '<span class="ind">  </span>';
    if (lead.length % 2 === 1) out += " ";
    while (rest.length) {
      let matched = false;
      for (const [cls, re] of TOKEN_RULES) {
        const hit = rest.match(re);
        if (hit && hit[0].length) {
          out += '<span class="tok-' + cls + '">' + escapeCode(hit[0]) + "</span>";
          rest = rest.slice(hit[0].length);
          matched = true;
          break;
        }
      }
      if (!matched) {
        out += escapeCode(rest[0]);
        rest = rest.slice(1);
      }
    }
    return out;
  }

  document.querySelectorAll('pre[data-lang="mbt"] > code').forEach(function (code) {
    const pre = code.parentElement;
    if (pre.dataset.highlighted === "true") return;
    code.innerHTML = code.textContent.split("\n").map(function (line) {
      return '<span class="code-line">' + highlightMoonBitLine(line) + "</span>";
    }).join("\n");
    pre.dataset.highlighted = "true";
    pre.classList.add("is-highlighted");
  });

  /* ── API reference filter ── */

  const filter = document.querySelector("[data-api-filter]");
  if (filter) {
    const entries = Array.from(document.querySelectorAll(".api-entry"));
    const packages = Array.from(document.querySelectorAll(".api-package"));
    const countNode = document.querySelector("[data-api-count]");
    const emptyNode = document.querySelector("[data-api-empty]");
    const total = entries.length;
    const update = function () {
      const needle = filter.value.trim().toLowerCase();
      let shown = 0;
      entries.forEach(function (entry) {
        const visible = needle === "" || entry.textContent.toLowerCase().includes(needle);
        entry.hidden = !visible;
        if (visible) shown += 1;
      });
      packages.forEach(function (section) {
        const anyVisible = Array.from(section.querySelectorAll(".api-entry")).some(function (entry) {
          return !entry.hidden;
        });
        section.classList.toggle("is-filtered-empty", !anyVisible);
      });
      if (countNode) {
        countNode.textContent =
          language() === "zh"
            ? shown + " / " + total + " 个条目"
            : shown + " of " + total + " entries";
      }
      if (emptyNode) emptyNode.hidden = shown !== 0;
    };
    filter.addEventListener("input", update);
    document.addEventListener("mooninfer:lang", update);
    update();
  }

  /* ── Station tabs (workbench chapters) ── */

  const stationTabs = Array.from(document.querySelectorAll("[data-station-tab]"));
  if (stationTabs.length) {
    const panels = stationTabs.map(function (tab) {
      return document.getElementById(tab.getAttribute("aria-controls"));
    });
    const select = function (index) {
      stationTabs.forEach(function (tab, i) {
        const active = i === index;
        tab.setAttribute("aria-selected", active ? "true" : "false");
        tab.tabIndex = active ? 0 : -1;
        if (panels[i]) panels[i].hidden = !active;
      });
    };
    stationTabs.forEach(function (tab, index) {
      tab.addEventListener("click", function () {
        select(index);
      });
      tab.addEventListener("keydown", function (event) {
        let next = null;
        if (event.key === "ArrowRight") next = (index + 1) % stationTabs.length;
        if (event.key === "ArrowLeft") next = (index - 1 + stationTabs.length) % stationTabs.length;
        if (event.key === "Home") next = 0;
        if (event.key === "End") next = stationTabs.length - 1;
        if (next === null) return;
        event.preventDefault();
        select(next);
        stationTabs[next].focus();
      });
    });
    const initial = stationTabs.findIndex(function (tab) {
      return tab.getAttribute("aria-selected") === "true";
    });
    select(initial >= 0 ? initial : 0);
  }

  /* ── Boot ── */

  applyTheme();
  applyLanguage();
  setInterval(applyTheme, 30000);
  if (media.addEventListener) media.addEventListener("change", applyTheme);
  requestRail();
})();
