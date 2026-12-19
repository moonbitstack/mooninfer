/* Live specimens for mooninfer. Every number below is returned by MoonBit code
   compiled from src/examples/browser/ into docs/engine/mooninfer.js at build time. */

const root = document.documentElement;

function language() {
  return root.getAttribute("data-lang") === "zh" ? "zh" : "en";
}

function t(en, zh) {
  return language() === "zh" ? zh : en;
}

function esc(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function bi(en, zh, cls) {
  const c = cls ? ' class="' + cls + '"' : "";
  return (
    "<span" +
    c +
    ' data-en="' +
    esc(en) +
    '" data-zh="' +
    esc(zh) +
    '">' +
    esc(t(en, zh)) +
    "</span>"
  );
}

function fmtNum(value, digits) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "0";
  return n.toFixed(digits);
}

function pct(value, digits) {
  return (Number(value) * 100).toFixed(digits === undefined ? 1 : digits) + "%";
}

function debounce(fn, ms) {
  let handle = null;
  return function () {
    const args = arguments;
    if (handle) clearTimeout(handle);
    handle = setTimeout(function () {
      handle = null;
      fn.apply(null, args);
    }, ms);
  };
}

function reducedMotion() {
  return (
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

function setRangeFill(input) {
  const min = Number(input.min || 0);
  const max = Number(input.max || 100);
  const val = Number(input.value);
  const ratio = max > min ? Math.min(1, Math.max(0, (val - min) / (max - min))) : 0;
  input.style.setProperty("--fill", (ratio * 100).toFixed(2) + "%");
}

function setStatus(kind, message) {
  document.querySelectorAll("[data-engine-status]").forEach(function (node) {
    node.textContent = message;
  });
  document.querySelectorAll("[data-engine-banner]").forEach(function (node) {
    node.classList.toggle("is-ready", kind === "ready");
    node.classList.toggle("is-error", kind === "error");
  });
}

function samplingRows(data) {
  const samples = Math.max(1, Number(data.samples) || 1);
  const raw = data.rawProbs || [];
  const counts = data.counts || [];
  const vocab = data.vocab || [];
  const rows = vocab.map(function (piece, i) {
    const count = Number(counts[i] || 0);
    const rawP = Math.max(0, Number(raw[i] || 0));
    return {
      i: i,
      piece: piece,
      count: count,
      emp: count / samples,
      raw: rawP,
    };
  });
  let maxV = 1e-9;
  rows.forEach(function (row) {
    if (row.emp > maxV) maxV = row.emp;
    if (row.raw > maxV) maxV = row.raw;
  });
  rows.sort(function (a, b) {
    return b.emp - a.emp || b.raw - a.raw || a.i - b.i;
  });
  rows.forEach(function (row) {
    row.empW = Math.min(100, (row.emp / maxV) * 100);
    row.rawW = Math.min(100, (row.raw / maxV) * 100);
  });
  return rows;
}

function barRowsHtml(data, compact) {
  return samplingRows(data)
    .map(function (row) {
      const title = t(
        "token #" + row.i + " · solid " + row.count + "/" + data.samples + " draws · hatched " + pct(row.raw),
        "词元 #" + row.i + " · 实心 " + row.count + "/" + data.samples + " 次采样 · 斜纹 " + pct(row.raw)
      );
      return (
        '<div class="bar-row' +
        (row.count === 0 ? " is-pruned" : "") +
        '" data-token="' +
        row.i +
        '">' +
        '<span class="bar-token" title="' +
        esc(row.piece) +
        '">' +
        esc(row.piece) +
        (compact ? "" : "<small>#" + row.i + "</small>") +
        "</span>" +
        '<span class="bar-track" title="' +
        esc(title) +
        '">' +
        '<span class="bar-raw" style="width:' +
        row.rawW.toFixed(2) +
        '%"></span>' +
        '<span class="bar-emp" style="width:' +
        row.empW.toFixed(2) +
        '%"></span>' +
        "</span>" +
        '<span class="bar-figure"><strong>' +
        (row.emp * 100).toFixed(1) +
        "%</strong>" +
        (compact ? "" : " · " + row.count) +
        "</span>" +
        "</div>"
      );
    })
    .join("");
}

function barLegendHtml() {
  return (
    '<div class="bar-legend">' +
    "<span><i class=\"lg-raw\"></i>" +
    bi(
      "Hatched: temperature-scaled model mass before truncation",
      "斜纹：截断前经温度缩放模型的概率质量"
    ) +
    "</span>" +
    "<span><i class=\"lg-emp\"></i>" +
    bi(
      "Solid: empirical mass from 1024 seeded samples through StandardSampler",
      "实心：StandardSampler 以 1024 个固定种子采样得到的经验分布"
    ) +
    "</span>" +
    "</div>"
  );
}

/* ── Homepage specimen ── */

function initHomeSampling(engine) {
  const mount = document.querySelector("[data-home-sampling]");
  if (!mount) return;
  const state = { temperature: 0.8, topK: 6, topP: 0.9, data: null };

  function controlsHtml() {
    return (
      '<div class="home-controls">' +
      '<div class="control-group"><label for="home-temp">' +
      bi("Temperature", "温度") +
      ' <span class="control-value" data-home-val="temperature">0.80</span></label>' +
      '<input id="home-temp" type="range" min="0" max="2" step="0.05" value="0.8" data-home-input="temperature">' +
      "</div>" +
      '<div class="control-group"><label for="home-topk">' +
      bi("Top-K", "Top-K") +
      ' <span class="control-value" data-home-val="topK">6</span></label>' +
      '<input id="home-topk" type="range" min="1" max="16" step="1" value="6" data-home-input="topK">' +
      "</div>" +
      '<div class="control-group"><label for="home-topp">' +
      bi("Top-P", "Top-P") +
      ' <span class="control-value" data-home-val="topP">0.90</span></label>' +
      '<input id="home-topp" type="range" min="0.05" max="1" step="0.05" value="0.9" data-home-input="topP">' +
      "</div>" +
      "</div>"
    );
  }

  function paint() {
    if (!state.data) return;
    const data = state.data;
    const argmax = Number(data.argmax || 0);
    const piece = data.vocab && data.vocab[argmax] !== undefined ? data.vocab[argmax] : "?";
    const summary = mount.querySelector("[data-home-summary]");
    const bars = mount.querySelector("[data-home-bars]");
    if (summary) {
      summary.innerHTML =
        bi("Argmax", "贪心首位") +
        " <strong>#" +
        argmax +
        " " +
        esc(piece) +
        "</strong> · " +
        bi("Distinct sampled", "不同采样结果") +
        " <strong>" +
        data.distinctSampled +
        "/" +
        data.vocab.length +
        "</strong> · " +
        bi("Draws", "采样数") +
        " <strong>" +
        data.samples +
        "</strong>";
    }
    if (bars) bars.innerHTML = barRowsHtml(data, true);
  }

  const run = debounce(function () {
    try {
      state.data = JSON.parse(
        engine.demo_sampling(state.temperature, state.topK, state.topP, 0, 1.0)
      );
      paint();
    } catch (error) {
      mount.innerHTML = '<div class="demo-error">' + esc(String(error)) + "</div>";
    }
  }, 70);

  mount.innerHTML =
    controlsHtml() +
    '<div class="home-summary" data-home-summary></div>' +
    '<div class="bar-chart home-bars" data-home-bars></div>' +
    '<div class="bar-legend"><span><i class="lg-raw"></i>' +
    bi("model mass", "模型概率质量") +
    "</span><span><i class=\"lg-emp\"></i>" +
    bi("1024 seeded draws", "1024 次固定种子采样") +
    "</span></div>";

  mount.querySelectorAll("[data-home-input]").forEach(function (input) {
    setRangeFill(input);
    const key = input.getAttribute("data-home-input");
    input.addEventListener("input", function () {
      state[key] = Number(input.value);
      const valueNode = mount.querySelector('[data-home-val="' + key + '"]');
      if (valueNode) {
        valueNode.textContent =
          key === "temperature"
            ? fmtNum(state[key], 2)
            : key === "topP"
              ? fmtNum(state[key], 2)
              : String(state[key]);
      }
      setRangeFill(input);
      run();
    });
  });
  run();
}

/* ── Workbench: continuous batching ── */

function initBatch(engine) {
  const controls = document.querySelector("[data-batch-controls]");
  const stage = document.querySelector("[data-batch-stage]");
  if (!controls || !stage) return;

  const state = { maxBatch: 6, maxTokens: 3, data: null, step: 0, timer: null };

  controls.innerHTML =
    "<h3>" +
    bi("Scheduler inputs", "调度器输入") +
    "</h3>" +
    '<div class="control-group"><label for="batch-max">' +
    bi("Token budget per step", "每步 token 预算") +
    ' <span class="control-value" data-batch-val="maxBatch">6</span></label>' +
    '<input id="batch-max" type="range" min="4" max="12" step="1" value="6" data-batch-input="maxBatch"></div>' +
    '<div class="control-group"><label for="batch-tokens">' +
    bi("Max generated per sequence", "每条序列最多生成") +
    ' <span class="control-value" data-batch-val="maxTokens">3</span></label>' +
    '<input id="batch-tokens" type="range" min="1" max="5" step="1" value="3" data-batch-input="maxTokens"></div>' +
    '<div class="control-actions"><button class="btn btn-sm btn-primary" type="button" data-batch-replay>' +
    bi("Replay trace", "重播轨迹") +
    "</button></div>" +
    '<p class="control-note">' +
    bi(
      "Five requests arrive over four steps. Each step schedules decode tokens first, then admits waiting prompts while the token budget lasts. The paged pool has 4 slots per block and 12 physical blocks.",
      "四个时间步内依次到达五条请求。每步先调度解码 token，再在预算允许时接纳等待中的提示词。分页池每块 4 个槽位，共 12 个物理块。"
    ) +
    "</p>";

  function stopTimer() {
    if (state.timer) {
      clearInterval(state.timer);
      state.timer = null;
    }
  }

  function peakStep(data) {
    let best = 0;
    let bestUsed = -1;
    data.steps.forEach(function (step, i) {
      if (step.usedBlocks > bestUsed) {
        bestUsed = step.usedBlocks;
        best = i;
      }
    });
    return best;
  }

  function stepStripHtml(data) {
    return data.steps
      .map(function (step, i) {
        return (
          '<button type="button" class="step-btn' +
          (i === state.step ? " is-active" : "") +
          '" data-step-index="' +
          i +
          '" aria-label="' +
          esc(t("View step " + (step.step + 1), "查看第 " + (step.step + 1) + " 步")) +
          '">S' +
          (step.step + 1) +
          "<small>" +
          step.emitted.length +
          " tok · " +
          step.usedBlocks +
          " blk</small></button>"
        );
      })
      .join("");
  }

  function poolHtml(numBlocks, tables) {
    const owners = {};
    tables.forEach(function (table) {
      table.blocks.forEach(function (bid) {
        if (!owners[bid]) owners[bid] = [];
        owners[bid].push(table.seq);
      });
    });
    let html = '<div class="pool-grid">';
    for (let b = 0; b < numBlocks; b += 1) {
      const list = owners[b] || [];
      const cls = list.length > 1 ? " is-owned is-shared" : list.length === 1 ? " is-owned" : "";
      const style = list.length
        ? "--owner: var(--seq-" +
          list[0] +
          ")" +
          (list.length > 1 ? "; --owner-2: var(--seq-" + list[1] + ")" : "")
        : "";
      html +=
        '<div class="pool-cell' +
        cls +
        '"' +
        (style ? ' style="' + style + '"' : "") +
        "><span>" +
        b +
        "</span><small>" +
        (list.length ? list.map(function (s) { return "s" + s; }).join("+") : "free") +
        "</small></div>";
    }
    return html + "</div>";
  }

  function paint() {
    const data = state.data;
    if (!data) return;
    const idx = Math.min(state.step, data.steps.length - 1);
    const step = data.steps[idx];
    const promptMap = {};
    const generated = {};
    data.steps.slice(0, idx + 1).forEach(function (current) {
      current.arrivals.forEach(function (arrival) {
        promptMap[arrival.seq] = arrival;
      });
      current.emitted.forEach(function (item) {
        if (!generated[item.seq]) generated[item.seq] = [];
        generated[item.seq].push(item);
      });
    });
    const newSeqs = {};
    step.emitted.forEach(function (item) {
      newSeqs[item.seq] = true;
    });
    const seqIds = Object.keys(promptMap)
      .map(Number)
      .sort(function (a, b) {
        return a - b;
      });

    const lanes = seqIds
      .map(function (sid) {
        const arrival = promptMap[sid];
        const table = step.tables.find(function (item) {
          return item.seq === sid;
        });
        const promptChips = arrival.prompt
          .map(function (tok, i) {
            return (
              '<span class="tok-chip is-prompt" title="prompt token #' +
              tok +
              '">' +
              esc(arrival.pieces[i]) +
              "<small>#" +
              tok +
              "</small></span>"
            );
          })
          .join("");
        const genChips = (generated[sid] || [])
          .map(function (item) {
            return (
              '<span class="tok-chip' +
              (newSeqs[sid] && item === (generated[sid] || []).slice(-1)[0] ? " is-new" : "") +
              '" title="sampled token #' +
              item.token +
              '">' +
              esc(item.piece) +
              "<small>#" +
              item.token +
              "</small></span>"
            );
          })
          .join("");
        const blockCells = table
          ? table.blocks
              .map(function (bid, i) {
                return (
                  (i ? '<span class="link"></span>' : "") +
                  '<span class="block-cell is-owned" style="--owner: var(--seq-' +
                  sid +
                  ')">' +
                  bid +
                  "</span>"
                );
              })
              .join("")
          : '<span class="block-cell">0</span>';
        return (
          '<div class="seq-lane" style="--owner: var(--seq-' +
          sid +
          ')">' +
          '<span class="seq-label"><i></i>SEQ ' +
          sid +
          "</span>" +
          '<span class="seq-tokens">' +
          promptChips +
          genChips +
          "</span>" +
          '<span class="seq-blocks" title="' +
          esc(t("logical → physical blocks", "逻辑块 → 物理块")) +
          '">' +
          blockCells +
          "</span>" +
          "</div>"
        );
      })
      .join("");

    const arrivalsHtml = step.arrivals.length
      ? step.arrivals
          .map(function (arrival) {
            return (
              '<span class="tok-chip is-prompt" style="--owner: var(--seq-' +
              arrival.seq +
              ')">seq ' +
              arrival.seq +
              " · " +
              esc(arrival.pieces.join(" ")) +
              "</span>"
            );
          })
          .join("")
      : '<span class="tok-chip">' + bi("no new arrivals", "没有新请求") + "</span>";

    const emittedHtml = step.emitted.length
      ? step.emitted
          .map(function (item) {
            return (
              '<span class="tok-chip is-new" style="--owner: var(--seq-' +
              item.seq +
              ')">s' +
              item.seq +
              " → " +
              esc(item.piece) +
              "</span>"
            );
          })
          .join("")
      : '<span class="tok-chip">' + bi("no tokens emitted", "没有新 token") + "</span>";

    const legend = [10, 11, 12, 13, 14]
      .map(function (sid) {
        return '<span style="--owner: var(--seq-' + sid + ')"><i></i>SEQ ' + sid + "</span>";
      })
      .join("");

    stage.innerHTML =
      '<div class="ledger-row">' +
      '<div class="ledger-cell"><strong>' +
      data.peakUsedBlocks +
      "/" +
      data.config.numBlocks +
      "</strong><span>" +
      bi("peak blocks used", "峰值占用块数") +
      "</span></div>" +
      '<div class="ledger-cell"><strong>' +
      data.totalEmitted +
      "</strong><span>" +
      bi("tokens emitted", "已生成 token") +
      "</span></div>" +
      '<div class="ledger-cell"><strong>' +
      data.steps.length +
      "</strong><span>" +
      bi("scheduler steps", "调度步数") +
      "</span></div>" +
      '<div class="ledger-cell"><strong>' +
      data.results.length +
      "/5</strong><span>" +
      bi("sequences finished", "已完成序列") +
      "</span></div>" +
      "</div>" +
      '<div class="stage-toolbar"><div class="step-strip">' +
      stepStripHtml(data) +
      "</div><span class=\"meta\">STEP " +
      (step.step + 1) +
      " / " +
      data.steps.length +
      " · BUDGET " +
      data.config.maxBatchTokens +
      "</span></div>" +
      '<div class="stage-panel">' +
      '<div class="stage-panel-head"><h4>' +
      bi("Step " + (step.step + 1) + " snapshot", "第 " + (step.step + 1) + " 步快照") +
      "</h4><span>waiting " +
      step.waiting +
      " · active " +
      step.active +
      " · finished " +
      step.finished +
      " · blocks " +
      step.usedBlocks +
      "/" +
      data.config.numBlocks +
      "</span></div>" +
      '<div class="readback-row"><span class="rb-label">' +
      bi("Arrivals", "到达") +
      "</span>" +
      arrivalsHtml +
      "</div>" +
      '<div class="readback-row"><span class="rb-label">' +
      bi("Emitted", "输出") +
      "</span>" +
      emittedHtml +
      "</div>" +
      '<div class="seq-lanes" style="margin-top:12px">' +
      (lanes || '<div class="demo-loading">' + bi("No sequence has arrived yet.", "尚未有序列到达。") + "</div>") +
      "</div>" +
      "</div>" +
      '<div class="stage-panel">' +
      '<div class="stage-panel-head"><h4>' +
      bi("Paged KV pool", "分页 KV 物理池") +
      "</h4><span>" +
      bi("occupied cells carry their physical block id", "占用格标注物理块编号") +
      "</span></div>" +
      poolHtml(data.config.numBlocks, step.tables) +
      '<div class="pool-legend">' +
      legend +
      "</div>" +
      "</div>";

    stage.querySelectorAll("[data-step-index]").forEach(function (button) {
      button.addEventListener("click", function () {
        stopTimer();
        state.step = Number(button.getAttribute("data-step-index"));
        paint();
      });
    });
  }

  function run() {
    try {
      state.data = JSON.parse(engine.demo_batch(state.maxBatch, state.maxTokens));
      state.step = peakStep(state.data);
      paint();
    } catch (error) {
      stage.innerHTML = '<div class="demo-error">' + esc(String(error)) + "</div>";
    }
  }

  const runSoon = debounce(run, 70);

  controls.querySelectorAll("[data-batch-input]").forEach(function (input) {
    setRangeFill(input);
    const key = input.getAttribute("data-batch-input");
    input.addEventListener("input", function () {
      state[key] = Number(input.value);
      const valNode = controls.querySelector('[data-batch-val="' + key + '"]');
      if (valNode) valNode.textContent = String(state[key]);
      setRangeFill(input);
      runSoon();
    });
  });

  const replay = controls.querySelector("[data-batch-replay]");
  if (replay) {
    replay.addEventListener("click", function () {
      stopTimer();
      if (!state.data) return;
      if (reducedMotion()) {
        state.step = state.data.steps.length - 1;
        paint();
        return;
      }
      state.step = 0;
      paint();
      state.timer = setInterval(function () {
        if (!state.data || state.step >= state.data.steps.length - 1) {
          stopTimer();
          return;
        }
        state.step += 1;
        paint();
      }, 900);
    });
  }

  run();
}

/* ── Workbench: paged and ring KV caches ── */

const SNAP_ZH = {
  fill: "seq 1 写入 5 个 token 槽位",
  fork: "seq 2 分叉 seq 1：两张块表共享同一批物理块",
  cow: "seq 2 追加 token：写时复制分离共享的尾块",
  release: "释放 seq 1；无共享的块归还物理池",
  expand: "seq 2 增长并申请新的逻辑块",
  drain: "释放 seq 2；物理池重新清空",
};

function initKv(engine) {
  const controls = document.querySelector("[data-kv-controls]");
  const stage = document.querySelector("[data-kv-stage]");
  if (!controls || !stage) return;

  const state = {
    blockSize: 4,
    numBlocks: 10,
    windowSize: 4,
    data: null,
    snapIndex: 2,
    ringFrame: 5,
    timer: null,
  };

  stage.innerHTML =
    '<div data-paged-stage><div class="demo-loading">Loading paged trace…</div></div>' +
    '<div data-ring-stage><div class="demo-loading">Loading ring trace…</div></div>';

  controls.innerHTML =
    "<h3>" +
    bi("Cache geometry", "缓存几何") +
    "</h3>" +
    '<div class="control-group"><span class="control-label">' +
    bi("Block size (slots)", "块大小（槽位）") +
    "</span>" +
    '<div class="segmented" role="group" aria-label="Block size">' +
    [2, 4, 8]
      .map(function (size) {
        return (
          '<button type="button" data-kv-blocksize="' +
          size +
          '"' +
          (size === state.blockSize ? ' class="is-active"' : "") +
          ">" +
          size +
          "</button>"
        );
      })
      .join("") +
    "</div></div>" +
    '<div class="control-group"><label for="kv-blocks">' +
    bi("Physical blocks", "物理块数") +
    ' <span class="control-value" data-kv-val="numBlocks">10</span></label>' +
    '<input id="kv-blocks" type="range" min="8" max="14" step="1" value="10" data-kv-input="numBlocks"></div>' +
    '<div class="control-group"><label for="kv-window">' +
    bi("Ring window", "环形窗口") +
    ' <span class="control-value" data-kv-val="windowSize">4</span></label>' +
    '<input id="kv-window" type="range" min="2" max="8" step="1" value="4" data-kv-input="windowSize"></div>' +
    '<div class="control-group"><label for="kv-frame">' +
    bi("Ring push", "环形推入") +
    ' <span class="control-value" data-kv-val="ringFrame">5 / 14</span></label>' +
    '<input id="kv-frame" type="range" min="1" max="14" step="1" value="5" data-kv-frame></div>' +
    '<div class="control-actions">' +
    '<button class="btn btn-sm btn-quiet" type="button" data-kv-ring-play>' +
    bi("Play ring", "播放环形") +
    "</button>" +
    '<button class="btn btn-sm btn-quiet" type="button" data-kv-snap-replay>' +
    bi("Replay paged", "重播分页") +
    "</button></div>" +
    '<p class="control-note">' +
    bi(
      "The paged cache appends real key/value vectors, forks the prefix table, appends again to trigger copy-on-write, then frees both sequences. The ring appends 14 markers one at a time into a fixed window; read_k reports exactly what survives.",
      "分页缓存写入真实键值向量、分叉前缀块表、再次追加以触发写时复制，然后释放两条序列。环形缓存把 14 个标记逐个写入固定窗口；read_k 返回真正留在窗口内的内容。"
    ) +
    "</p>";

  function stopTimer() {
    if (state.timer) {
      clearInterval(state.timer);
      state.timer = null;
    }
  }

  function seqStyle(seq) {
    return "--owner: var(--seq-" + seq + ")";
  }

  function paintPool(numBlocks, tables) {
    const owners = {};
    tables.forEach(function (table) {
      table.blocks.forEach(function (bid) {
        if (!owners[bid]) owners[bid] = [];
        owners[bid].push(table.seq);
      });
    });
    let html = '<div class="pool-grid">';
    for (let b = 0; b < numBlocks; b += 1) {
      const list = owners[b] || [];
      const cls = list.length > 1 ? " is-owned is-shared" : list.length === 1 ? " is-owned" : "";
      const style = list.length
        ? seqStyle(list[0]) + (list.length > 1 ? "; --owner-2: var(--seq-" + list[1] + ")" : "")
        : "";
      html +=
        '<div class="pool-cell' +
        cls +
        '"' +
        (style ? ' style="' + style + '"' : "") +
        "><span>" +
        b +
        "</span><small>" +
        (list.length ? list.map(function (s) { return "s" + s; }).join("+") : "free") +
        "</small></div>";
    }
    return html + "</div>";
  }

  function snapshotNote(snap) {
    const zh = SNAP_ZH[snap.label];
    return bi(snap.note, zh || snap.note);
  }

  function paintPaged() {
    const target = stage.querySelector("[data-paged-stage]");
    if (!target || !state.data) return;
    const paged = state.data.paged;
    const snap = paged.snapshots[state.snapIndex] || paged.snapshots[0];
    const tabs = paged.snapshots
      .map(function (item, i) {
        return (
          '<button type="button" class="snap-btn' +
          (i === state.snapIndex ? " is-active" : "") +
          '" data-snap-index="' +
          i +
          '">' +
          String(i + 1).padStart(2, "0") +
          " " +
          esc(item.label) +
          "</button>"
        );
      })
      .join("");
    const tables = snap.seqs.map(function (seq) {
      return { seq: seq.seq, blocks: seq.blocks };
    });
    const seqRows = snap.seqs.length
      ? snap.seqs
          .map(function (seq) {
            const blocks = seq.blocks
              .map(function (bid, i) {
                return (
                  (i ? '<span class="link"></span>' : "") +
                  '<span class="block-cell is-owned" style="' +
                  seqStyle(seq.seq) +
                  '">' +
                  bid +
                  "</span>"
                );
              })
              .join("");
            return (
              '<div class="seq-lane" style="' +
              seqStyle(seq.seq) +
              '">' +
              '<span class="seq-label"><i></i>SEQ ' +
              seq.seq +
              "</span>" +
              '<span class="seq-blocks">' +
              blocks +
              ' <span class="tok-chip is-prompt">len ' +
              seq.len +
              "</span></span>" +
              '<span class="tok-chip">' +
              bi("logical → physical", "逻辑 → 物理") +
              "</span>" +
              '<div class="readback-row" style="grid-column:2 / -1"><span class="rb-label">read_k</span><code>[' +
              seq.keys.map(function (v) { return Math.round(v); }).join(", ") +
              ']</code><span class="rb-label">read_v</span><code>[' +
              seq.vals.map(function (v) { return Math.round(v); }).join(", ") +
              "]</code></div>" +
              "</div>"
            );
          })
          .join("")
      : '<div class="demo-loading">' +
        bi("Both sequences are released; no block table survives.", "两条序列均已释放，没有块表留存。") +
        "</div>";

    target.innerHTML =
      '<div class="stage-panel">' +
      '<div class="stage-panel-head"><h4>' +
      bi("Paged KV · prefix sharing", "分页 KV · 前缀共享") +
      "</h4><span>used " +
      snap.used +
      " / " +
      paged.numBlocks +
      " · free " +
      snap.free +
      "</span></div>" +
      '<div class="snapshot-tabs">' +
      tabs +
      "</div>" +
      '<p class="snapshot-note">' +
      snapshotNote(snap) +
      "</p>" +
      '<div class="stage-split">' +
      "<div>" +
      paintPool(paged.numBlocks, tables) +
      '<div class="pool-legend">' +
      '<span style="' + seqStyle(1) + '"><i></i>SEQ 1</span>' +
      '<span style="' + seqStyle(2) + '"><i></i>SEQ 2</span>' +
      "<span>" +
      bi("hatched = shared physical block", "斜纹 = 共享物理块") +
      "</span>" +
      "</div>" +
      "</div>" +
      '<div class="seq-lanes">' +
      seqRows +
      "</div>" +
      "</div>" +
      "</div>";

    target.querySelectorAll("[data-snap-index]").forEach(function (button) {
      button.addEventListener("click", function () {
        stopTimer();
        state.snapIndex = Number(button.getAttribute("data-snap-index"));
        paintPaged();
      });
    });
  }

  function ringSvg(ring, frameIndex) {
    const frame = ring.frames[frameIndex] || ring.frames[0];
    const w = ring.windowSize;
    const cx = 140;
    const cy = 140;
    const r = 94;
    const slotR = w > 6 ? 23 : 27;
    const slots = [];
    for (let i = 0; i < w; i += 1) slots.push({ token: null, newest: false });
    const len = frame.keys.length;
    const newestSlot = (((frame.pushed - 1) % w) + w) % w;
    frame.keys.forEach(function (key, idx) {
      const age = len - 1 - idx;
      const slot = (((frame.pushed - 1 - age) % w) + w) % w;
      slots[slot] = { token: Math.round(key), newest: slot === newestSlot };
    });
    let svg =
      '<svg class="ring-dial" viewBox="0 0 280 280" role="img" aria-label="' +
      esc(t("Ring window with " + frame.len + " of " + w + " slots filled", "环形窗口，已占用 " + frame.len + " / " + w + " 个槽位")) +
      '">' +
      '<circle class="ring-orbit" cx="140" cy="140" r="' +
      r +
      '"/>';
    for (let i = 0; i < w; i += 1) {
      const angle = -Math.PI / 2 + (i * Math.PI * 2) / w;
      const x = cx + Math.cos(angle) * r;
      const y = cy + Math.sin(angle) * r;
      const lx = cx + Math.cos(angle) * (r + 33);
      const ly = cy + Math.sin(angle) * (r + 33);
      const filled = slots[i].token !== null;
      const cls =
        "ring-slot" +
        (filled ? " is-filled" : "") +
        (slots[i].newest ? " is-newest" : "");
      svg +=
        '<circle class="' +
        cls +
        '" cx="' +
        x.toFixed(1) +
        '" cy="' +
        y.toFixed(1) +
        '" r="' +
        slotR +
        '"/>';
      if (filled) {
        svg +=
          '<text class="ring-token" x="' +
          x.toFixed(1) +
          '" y="' +
          y.toFixed(1) +
          '">' +
          slots[i].token +
          "</text>";
      }
      svg +=
        '<text class="ring-slot-no" x="' +
        lx.toFixed(1) +
        '" y="' +
        ly.toFixed(1) +
        '">' +
        i +
        "</text>";
    }
    svg +=
      '<text class="ring-center-k" x="140" y="127">WINDOW</text>' +
      '<text class="ring-center-v" x="140" y="152">' +
      frame.len +
      "/" +
      w +
      "</text>" +
      '<text class="ring-center-k" x="140" y="172">PUSHED ' +
      frame.pushed +
      " / " +
      ring.totalPushed +
      "</text>" +
      "</svg>";
    return { svg: svg, frame: frame };
  }

  function paintRing() {
    const target = stage.querySelector("[data-ring-stage]");
    if (!target || !state.data) return;
    const ring = state.data.ring;
    const out = ringSvg(ring, state.ringFrame);
    const f = out.frame;
    const evicted = Math.max(0, f.pushed - ring.windowSize);
    const frameVal = controls.querySelector('[data-kv-val="ringFrame"]');
    if (frameVal) frameVal.textContent = state.ringFrame + 1 + " / " + ring.frames.length;
    target.innerHTML =
      '<div class="stage-panel">' +
      '<div class="stage-panel-head"><h4>' +
      bi("Ring KV · sliding window", "环形 KV · 滑动窗口") +
      "</h4><span>window " +
      ring.windowSize +
      " · token " +
      f.pushed +
      " / " +
      ring.totalPushed +
      "</span></div>" +
      '<div class="ring-wrap">' +
      out.svg +
      '<div class="ring-readback">' +
      "<div>" +
      bi("Frame after push", "推入后帧") +
      " #" +
      f.pushed +
      " · len " +
      f.len +
      " / " +
      ring.windowSize +
      "</div>" +
      "<div>read_k → <code>[" +
      f.keys.map(function (v) { return Math.round(v); }).join(", ") +
      "]</code></div>" +
      "<div>read_v → <code>[" +
      f.vals.map(function (v) { return Math.round(v); }).join(", ") +
      "]</code></div>" +
      "<div>" +
      (evicted > 0
        ? bi(
            "Evicted so far: tokens 1–" + Math.min(evicted, ring.totalPushed),
            "已被覆盖：token 1–" + Math.min(evicted, ring.totalPushed)
          )
        : bi("Window is still filling; nothing evicted.", "窗口仍在填充，尚未覆盖任何 token。")) +
      "</div>" +
      "</div>" +
      "</div>" +
      "</div>";
  }

  function paint() {
    if (!state.data) return;
    paintPaged();
    paintRing();
  }

  function run() {
    try {
      state.data = JSON.parse(
        engine.demo_kv(state.blockSize, state.numBlocks, state.windowSize)
      );
      if (state.snapIndex >= state.data.paged.snapshots.length) state.snapIndex = 0;
      paint();
    } catch (error) {
      stage.innerHTML = '<div class="demo-error">' + esc(String(error)) + "</div>";
    }
  }

  const runSoon = debounce(run, 60);

  controls.querySelectorAll("[data-kv-blocksize]").forEach(function (button) {
    button.addEventListener("click", function () {
      state.blockSize = Number(button.getAttribute("data-kv-blocksize"));
      controls.querySelectorAll("[data-kv-blocksize]").forEach(function (other) {
        other.classList.toggle("is-active", other === button);
      });
      run();
    });
  });

  controls.querySelectorAll("[data-kv-input]").forEach(function (input) {
    setRangeFill(input);
    const key = input.getAttribute("data-kv-input");
    input.addEventListener("input", function () {
      state[key] = Number(input.value);
      const valNode = controls.querySelector('[data-kv-val="' + key + '"]');
      if (valNode) valNode.textContent = String(state[key]);
      setRangeFill(input);
      if (key === "windowSize") {
        state.ringFrame = Math.min(14, state.windowSize + 1);
        const frameInput = controls.querySelector("[data-kv-frame]");
        if (frameInput) {
          frameInput.value = String(state.ringFrame);
          setRangeFill(frameInput);
        }
      }
      runSoon();
    });
  });

  const frameInput = controls.querySelector("[data-kv-frame]");
  if (frameInput) {
    setRangeFill(frameInput);
    frameInput.addEventListener("input", function () {
      stopTimer();
      state.ringFrame = Number(frameInput.value) - 1;
      if (state.data && state.ringFrame >= state.data.ring.frames.length) {
        state.ringFrame = state.data.ring.frames.length - 1;
      }
      paintRing();
    });
  }

  const playRing = controls.querySelector("[data-kv-ring-play]");
  if (playRing) {
    playRing.addEventListener("click", function () {
      stopTimer();
      if (!state.data) return;
      const total = state.data.ring.frames.length;
      if (reducedMotion()) {
        state.ringFrame = total - 1;
        if (frameInput) {
          frameInput.value = String(total);
          setRangeFill(frameInput);
        }
        paintRing();
        return;
      }
      state.ringFrame = 0;
      if (frameInput) {
        frameInput.value = "1";
        setRangeFill(frameInput);
      }
      paintRing();
      state.timer = setInterval(function () {
        if (!state.data || state.ringFrame >= state.data.ring.frames.length - 1) {
          stopTimer();
          return;
        }
        state.ringFrame += 1;
        if (frameInput) {
          frameInput.value = String(state.ringFrame + 1);
          setRangeFill(frameInput);
        }
        paintRing();
      }, 620);
    });
  }

  const snapReplay = controls.querySelector("[data-kv-snap-replay]");
  if (snapReplay) {
    snapReplay.addEventListener("click", function () {
      stopTimer();
      if (!state.data) return;
      const total = state.data.paged.snapshots.length;
      if (reducedMotion()) {
        state.snapIndex = total - 1;
        paintPaged();
        return;
      }
      state.snapIndex = 0;
      paintPaged();
      state.timer = setInterval(function () {
        if (!state.data || state.snapIndex >= state.data.paged.snapshots.length - 1) {
          stopTimer();
          return;
        }
        state.snapIndex += 1;
        paintPaged();
      }, 980);
    });
  }

  run();
}

/* ── Workbench: sampling ── */

function initSampling(engine) {
  const controls = document.querySelector("[data-sampling-controls]");
  const stage = document.querySelector("[data-sampling-stage]");
  if (!controls || !stage) return;

  const state = {
    temperature: 0.8,
    topK: 8,
    topP: 0.9,
    minP: 0.0,
    repeatPenalty: 1.0,
    data: null,
  };

  const definitions = [
    { key: "temperature", id: "samp-temp", en: "Temperature", zh: "温度", min: 0, max: 2, step: 0.05, value: 0.8, digits: 2 },
    { key: "topK", id: "samp-topk", en: "Top-K", zh: "Top-K", min: 1, max: 16, step: 1, value: 8, digits: 0 },
    { key: "topP", id: "samp-topp", en: "Top-P", zh: "Top-P", min: 0.05, max: 1, step: 0.05, value: 0.9, digits: 2 },
    { key: "minP", id: "samp-minp", en: "Min-P", zh: "Min-P", min: 0, max: 0.5, step: 0.05, value: 0, digits: 2 },
    { key: "repeatPenalty", id: "samp-repeat", en: "Repeat penalty", zh: "重复惩罚", min: 1, max: 2, step: 0.05, value: 1, digits: 2 },
  ];

  controls.innerHTML =
    "<h3>" +
    bi("Sampling controls", "采样控制") +
    "</h3>" +
    '<div class="slider-grid">' +
    definitions
      .map(function (def) {
        return (
          '<div class="control-group"><label for="' +
          def.id +
          '">' +
          bi(def.en, def.zh) +
          ' <span class="control-value" data-samp-val="' +
          def.key +
          '">' +
          fmtNum(def.value, def.digits) +
          "</span></label>" +
          '<input id="' +
          def.id +
          '" type="range" min="' +
          def.min +
          '" max="' +
          def.max +
          '" step="' +
          def.step +
          '" value="' +
          def.value +
          '" data-samp-input="' +
          def.key +
          '"></div>'
        );
      })
      .join("") +
    "</div>" +
    '<p class="control-note" style="margin-top:16px">' +
    bi(
      "Logits come from a real one-layer synthetic transformer forward pass over prompt tokens [1, 9, 10]. Each point of the solid distribution is the outcome of StandardSampler with its own seed; history [1, 9, 10] exercises the repeat penalty.",
      "Logits 来自真实单层合成 Transformer 对提示词 [1, 9, 10] 的前向计算。实心分布的每个点都是 StandardSampler 在独立种子下的采样结果；历史 [1, 9, 10] 用于体现重复惩罚。"
    ) +
    "</p>";

  function paint() {
    if (!state.data) return;
    const data = state.data;
    const summary = stage.querySelector("[data-sampling-summary]");
    const bars = stage.querySelector("[data-sampling-bars]");
    const argmax = Number(data.argmax || 0);
    const piece = data.vocab && data.vocab[argmax] !== undefined ? data.vocab[argmax] : "?";
    if (summary) {
      summary.innerHTML =
        bi("Argmax", "贪心首位") +
        " <strong>#" +
        argmax +
        " " +
        esc(piece) +
        "</strong> · " +
        bi("Distinct sampled", "实际抽到") +
        " <strong>" +
        data.distinctSampled +
        "/" +
        data.vocab.length +
        "</strong> · " +
        bi("Draws", "采样数") +
        " <strong>" +
        data.samples +
        "</strong> · history [1, 9, 10]";
    }
    if (bars) bars.innerHTML = barRowsHtml(data, false);
  }

  const run = debounce(function () {
    try {
      state.data = JSON.parse(
        engine.demo_sampling(
          state.temperature,
          state.topK,
          state.topP,
          state.minP,
          state.repeatPenalty
        )
      );
      paint();
    } catch (error) {
      stage.innerHTML = '<div class="demo-error">' + esc(String(error)) + "</div>";
    }
  }, 70);

  stage.innerHTML =
    '<div class="stage-panel">' +
    '<div class="stage-panel-head"><h4>' +
    bi("Seeded event ledger", "固定种子采样台账") +
    "</h4><span>StandardSampler · 1024 draws</span></div>" +
    '<div class="sampling-summary" data-sampling-summary></div>' +
    '<div class="bar-chart" data-sampling-bars></div>' +
    barLegendHtml() +
    "</div>";

  controls.querySelectorAll("[data-samp-input]").forEach(function (input) {
    setRangeFill(input);
    const key = input.getAttribute("data-samp-input");
    const def = definitions.find(function (item) { return item.key === key; });
    input.addEventListener("input", function () {
      state[key] = Number(input.value);
      const valNode = controls.querySelector('[data-samp-val="' + key + '"]');
      if (valNode) valNode.textContent = fmtNum(state[key], def.digits);
      setRangeFill(input);
      run();
    });
  });

  run();
}

/* ── Workbench: JSON Schema constrained decoding ── */

function initSchema(engine) {
  const controls = document.querySelector("[data-schema-controls]");
  const stage = document.querySelector("[data-schema-stage]");
  if (!controls || !stage) return;

  const state = { maxSteps: 10, data: null };

  controls.innerHTML =
    "<h3>" +
    bi("Constraint controls", "约束控制") +
    "</h3>" +
    '<div class="control-group"><label for="schema-steps">' +
    bi("Max decoding steps", "最大解码步数") +
    ' <span class="control-value" data-schema-val>10</span></label>' +
    '<input id="schema-steps" type="range" min="4" max="12" step="1" value="10" data-schema-input></div>' +
    '<p class="control-note">' +
    bi(
      "A 16-token vocabulary mixes structural JSON pieces with invalid distractors such as bad, ok, ], #, @, ! and ?. JsonSchemaProcessor masks every token whose extension fails the prefix grammar or the completed schema, then StandardSampler takes the argmax of what remains.",
      "16 个 token 的词表混合了 JSON 结构片段与 bad、ok、]、#、@、!、? 等非法干扰项。JsonSchemaProcessor 会屏蔽所有延伸后不符合前缀文法或完整 schema 的 token，随后由 StandardSampler 在剩余项中取最大值。"
    ) +
    "</p>";

  function paint() {
    const data = state.data;
    if (!data) return;
    let formattedSchema = data.schema;
    try {
      formattedSchema = JSON.stringify(JSON.parse(data.schema), null, 2);
    } catch (_) {
      formattedSchema = data.schema;
    }
    const vocabStrip = (data.vocab || [])
      .map(function (piece, i) {
        return '<span class="vocab-chip">' + esc(piece) + "<small>#" + i + "</small></span>";
      })
      .join("");
    const steps = (data.steps || [])
      .map(function (step, i) {
        const allowed = (step.allowed || [])
          .map(function (tok) {
            const chosen = tok.token === step.chosen;
            return (
              '<span class="allowed-chip' +
              (chosen ? " is-chosen" : "") +
              '"><code>' +
              esc(tok.piece) +
              "</code><em>" +
              pct(tok.probability, 0) +
              "</em></span>"
            );
          })
          .join("");
        const agrees = step.rawArgmax === step.chosen;
        return (
          '<div class="schema-step">' +
          '<span class="schema-step-no">' +
          String(i + 1).padStart(2, "0") +
          "</span>" +
          '<div class="schema-step-body">' +
          '<div class="schema-step-top">' +
          '<span class="raw-pick">' +
          bi("free argmax", "无约束首位") +
          " <code>" +
          esc(step.rawPiece) +
          "</code> #" +
          step.rawArgmax +
          "</span>" +
          '<span class="step-arrow" aria-hidden="true"></span>' +
          '<span class="chosen-pick">' +
          bi("chosen", "选中") +
          " <code>" +
          esc(step.chosenPiece) +
          "</code> #" +
          step.chosen +
          "</span>" +
          "<span>" +
          (agrees ? bi("agrees", "一致") : bi("mask redirected", "被掩码改写")) +
          "</span>" +
          '<span class="prefix-readout">prefix <code>' +
          esc(step.prefixAfter) +
          "</code></span>" +
          "</div>" +
          '<div class="allowed-chips">' +
          allowed +
          "</div>" +
          "</div>" +
          "</div>"
        );
      })
      .join("");

    const finalGood = data.final && data.final.valid && data.final.complete;
    stage.innerHTML =
      '<div class="stage-panel">' +
      '<div class="stage-panel-head"><h4>' +
      bi("Schema under grammar", "文法下的 Schema") +
      "</h4><span>JsonSchemaProcessor · moonpsec + moonschema</span></div>" +
      '<div class="stage-split">' +
      "<div><div class=\"control-label\">" +
      bi("Target schema", "目标 schema") +
      '</div><pre class="schema-code"><code>' +
      esc(formattedSchema) +
      "</code></pre></div>" +
      '<div><div class="control-label">' +
      bi("Vocabulary · 16 tokens", "词表 · 16 个 token") +
      '</div><div class="vocab-strip">' +
      vocabStrip +
      "</div>" +
      '<div class="readback-row" style="margin-top:12px"><span class="rb-label">' +
      bi("Seed context", "起始上下文") +
      "</span><code>[" +
      (data.prompt && data.prompt.ids ? data.prompt.ids.join(", ") : "") +
      "]</code><code>" +
      esc(data.prompt && data.prompt.pieces ? data.prompt.pieces.join(" ") : "") +
      "</code></div></div>" +
      "</div>" +
      '<div class="schema-compare">' +
      '<div class="schema-card"><div class="schema-card-head"><span>' +
      bi("Unconstrained greedy", "无约束贪心") +
      '</span><span class="seal is-bad">' +
      bi("invalid JSON", "非法 JSON") +
      "</span></div><div class=\"schema-output is-raw is-invalid\">" +
      esc(data.unconstrained.text) +
      "</div></div>" +
      '<div class="schema-card"><div class="schema-card-head"><span>' +
      bi("Grammar-bound", "受文法约束") +
      '</span><span class="seal ' +
      (finalGood ? "is-good" : "is-bad") +
      '">' +
      (finalGood ? bi("valid · complete", "合法 · 完整") : bi("incomplete", "未完成")) +
      "</span></div><div class=\"schema-output\">" +
      esc(data.final ? data.final.text : "") +
      "</div></div>" +
      "</div>" +
      '<div class="control-label" style="margin-bottom:8px">' +
      bi("Allowed set at each step", "每一步的允许集合") +
      "</div>" +
      '<div class="schema-steps">' +
      (steps || '<div class="demo-loading">' + bi("No steps.", "没有步骤。") + "</div>") +
      "</div>" +
      "</div>";
  }

  function run() {
    try {
      state.data = JSON.parse(engine.demo_schema(state.maxSteps));
      paint();
    } catch (error) {
      stage.innerHTML = '<div class="demo-error">' + esc(String(error)) + "</div>";
    }
  }

  const runSoon = debounce(run, 60);
  const input = controls.querySelector("[data-schema-input]");
  if (input) {
    setRangeFill(input);
    input.addEventListener("input", function () {
      state.maxSteps = Number(input.value);
      const valNode = controls.querySelector("[data-schema-val]");
      if (valNode) valNode.textContent = String(state.maxSteps);
      setRangeFill(input);
      runSoon();
    });
  }

  run();
}

/* ── Boot ── */

async function boot() {
  const hasDemo = document.querySelector("[data-demo-app]");
  if (!hasDemo) return;
  setStatus("loading", t("Loading compiled engine…", "正在载入已编译引擎…"));
  try {
    const moduleUrl = new URL("../engine/mooninfer.js", import.meta.url).href;
    const engine = await import(moduleUrl);
    setStatus("ready", t("Compiled engine ready", "已编译引擎就绪"));
    initHomeSampling(engine);
    initBatch(engine);
    initKv(engine);
    initSampling(engine);
    initSchema(engine);
  } catch (error) {
    setStatus("error", t("Engine failed to load: ", "引擎加载失败：") + String(error));
    document.querySelectorAll("[data-home-sampling], [data-batch-stage], [data-kv-stage], [data-sampling-stage], [data-schema-stage]").forEach(function (node) {
      node.innerHTML = '<div class="demo-error">' + esc(String(error)) + "</div>";
    });
  }
}

boot();
