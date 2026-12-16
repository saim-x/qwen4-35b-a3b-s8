(() => {
  "use strict";

  const TOTAL_RAM_MIB = 3680;
  const BUDGETS = [64, 128, 256, 512];

  const state = {
    messages: [],
    generating: false,
    serverState: "connecting",
    think: false,
    budgetIndex: 1, // 128 tok default for snappy demos
    abortController: null,
    xrayOpen: false,
    sessionFlashMib: 0,
    turnTokens: 0,
    turnWallMs: 0,
    turnFlashMib: 0,
    tpsHistory: [],
    lastSummary: null,
    activeAssistant: null,
    stickToBottom: true,
    lastTempC: -1,
    lastCpuPct: -1,
    cpuThreads: 8
  };

  const els = {
    modelChip: document.getElementById("model-chip"),
    statusPill: document.getElementById("status-pill"),
    statusText: document.getElementById("status-text"),
    btnXray: document.getElementById("btn-xray"),
    btnNewChat: document.getElementById("btn-new-chat"),
    telemetryStrip: document.getElementById("telemetry-strip"),
    xrayPanel: document.getElementById("xray-panel"),
    mTps: document.getElementById("m-tps"),
    mCpu: document.getElementById("m-cpu"),
    mFlash: document.getElementById("m-flash"),
    mRam: document.getElementById("m-ram"),
    xStepMeta: document.getElementById("x-step-meta"),
    xTempMeta: document.getElementById("x-temp-meta"),
    barCpu: document.getElementById("bar-cpu"),
    xCpuLoad: document.getElementById("x-cpu-load"),
    xBigMhz: document.getElementById("x-big-mhz"),
    xLittleMhz: document.getElementById("x-little-mhz"),
    xBatt: document.getElementById("x-batt"),
    xSwap: document.getElementById("x-swap"),
    xFreeRam: document.getElementById("x-free-ram"),
    xPrefill: document.getElementById("x-prefill"),
    xAvgTps: document.getElementById("x-avg-tps"),
    xMajflt: document.getElementById("x-majflt"),
    xOverlapPct: document.getElementById("x-overlap-pct"),
    barCompute: document.getElementById("bar-compute"),
    barStall: document.getElementById("bar-stall"),
    xComputeMs: document.getElementById("x-compute-ms"),
    xStallMs: document.getElementById("x-stall-ms"),
    xReadTok: document.getElementById("x-read-tok"),
    xHwMeta: document.getElementById("x-hw-meta"),
    barRam: document.getElementById("bar-ram"),
    sparkline: document.getElementById("sparkline"),
    chatScroll: document.getElementById("chat-scroll"),
    emptyState: document.getElementById("empty-state"),
    demoPrompts: document.getElementById("demo-prompts"),
    messagesEl: document.getElementById("messages"),
    composerForm: document.getElementById("composer-form"),
    promptInput: document.getElementById("prompt-input"),
    btnThink: document.getElementById("btn-think"),
    thinkLabel: document.getElementById("think-label"),
    btnBudget: document.getElementById("btn-budget"),
    budgetLabel: document.getElementById("budget-label"),
    ctxCounter: document.getElementById("ctx-counter"),
    btnSend: document.getElementById("btn-send"),
    sendLabel: document.getElementById("send-label")
  };

  function setStatus(kind, label) {
    els.statusPill.className = "status-pill status-" + kind;
    els.statusText.textContent = label;
  }

  function updateComposerButton() {
    if (state.generating) {
      els.btnSend.classList.add("is-stop");
      els.btnSend.type = "button";
      els.btnSend.setAttribute("aria-label", "Stop generation");
      els.sendLabel.textContent = "Stop";
      els.btnSend.disabled = false;
    } else {
      els.btnSend.classList.remove("is-stop");
      els.btnSend.type = "submit";
      els.btnSend.setAttribute("aria-label", "Send message");
      els.sendLabel.textContent = "Send";
      els.btnSend.disabled = state.serverState !== "ready";
    }
  }

  function updateMsgCounter() {
    const n = state.messages.length;
    els.ctxCounter.textContent = n === 1 ? "1 msg" : n + " msgs";
    els.emptyState.hidden = n > 0;
  }

  function toggleXray(force) {
    state.xrayOpen = typeof force === "boolean" ? force : !state.xrayOpen;
    els.xrayPanel.hidden = !state.xrayOpen;
    els.btnXray.setAttribute("aria-expanded", String(state.xrayOpen));
    els.telemetryStrip.setAttribute("aria-expanded", String(state.xrayOpen));
    if (state.xrayOpen) {
      requestAnimationFrame(drawSparkline);
    }
  }

  function fmtGiB(mib) {
    if (!Number.isFinite(mib) || mib <= 0) return "0.0 GiB";
    if (mib < 1024) return mib.toFixed(0) + " MiB";
    return (mib / 1024).toFixed(2) + " GiB";
  }

  function updateRamDisplay(rssMib) {
    if (!Number.isFinite(rssMib) || rssMib <= 0) return;
    const gib = rssMib / 1024;
    els.mRam.textContent = gib.toFixed(2) + " / 3.6G";
    const pct = Math.max(4, Math.min(100, (rssMib / TOTAL_RAM_MIB) * 100));
    els.barRam.style.width = pct.toFixed(1) + "%";
  }

  function drawSparkline() {
    const canvas = els.sparkline;
    if (!canvas || els.xrayPanel.hidden) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(120, Math.floor(rect.width));
    const h = Math.max(40, Math.floor(rect.height));
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // Subtle baseline grid
    ctx.strokeStyle = "rgba(255,255,255,0.05)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h * 0.5);
    ctx.lineTo(w, h * 0.5);
    ctx.stroke();

    const pts = state.tpsHistory;
    if (pts.length < 2) {
      ctx.fillStyle = "rgba(138,139,148,0.65)";
      ctx.font = '11px "DM Sans", sans-serif';
      ctx.fillText("Waiting for live token stream...", 10, h * 0.56);
      return;
    }

    const maxVal = Math.max(1.5, ...pts) * 1.12;
    const padX = 6;
    const padY = 6;
    const spanW = w - padX * 2;
    const spanH = h - padY * 2;

    const coords = pts.map((v, i) => ({
      x: padX + (i / (pts.length - 1)) * spanW,
      y: padY + spanH - Math.min(1, v / maxVal) * spanH
    }));

    // Soft emerald fill under curve
    const grad = ctx.createLinearGradient(0, padY, 0, h);
    grad.addColorStop(0, "rgba(76, 178, 109, 0.28)");
    grad.addColorStop(1, "rgba(76, 178, 109, 0.0)");
    ctx.beginPath();
    ctx.moveTo(coords[0].x, h - padY);
    for (const c of coords) ctx.lineTo(c.x, c.y);
    ctx.lineTo(coords[coords.length - 1].x, h - padY);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Crisp trace line
    ctx.beginPath();
    ctx.moveTo(coords[0].x, coords[0].y);
    for (let i = 1; i < coords.length; i++) ctx.lineTo(coords[i].x, coords[i].y);
    ctx.strokeStyle = "#4cb26d";
    ctx.lineWidth = 1.75;
    ctx.lineJoin = "round";
    ctx.stroke();

    // Latest point dot
    const last = coords[coords.length - 1];
    ctx.beginPath();
    ctx.arc(last.x, last.y, 2.8, 0, Math.PI * 2);
    ctx.fillStyle = "#6ee798";
    ctx.fill();
  }

  function applyStateEvent(info) {
    if (!info || typeof info !== "object") return;
    const st = info.state || "empty";
    state.serverState = st;

    if (info.model && typeof info.model === "object") {
      if (info.model.name) {
        if (/S8-Turbo/i.test(info.model.name)) {
          els.modelChip.textContent = "35B-A3B · S8-Turbo v3";
        } else {
          const m = info.model.name.match(/(UD-[A-Za-z0-9_]+|IQ[0-9]_[A-Za-z0-9]+|Q[0-9]_[A-Za-z0-9_]+)/);
          els.modelChip.textContent = m ? "35B-A3B · " + m[1] : "35B-A3B";
        }
      }
      if (typeof info.model.rss_mib === "number" && info.model.rss_mib > 0) {
        updateRamDisplay(info.model.rss_mib);
      }
    }

    if (info.host && typeof info.host === "object") {
      const cores = info.host.cpu_threads || 8;
      state.cpuThreads = cores;
      els.xHwMeta.textContent = "SM-G950F · Exynos 8895 (" + cores + "T) · Mali-G71";
      if (els.mRam.textContent.startsWith("—") && typeof info.host.ram_total_mib === "number" && typeof info.host.ram_available_mib === "number") {
        const usedMib = Math.max(0, info.host.ram_total_mib - info.host.ram_available_mib);
        updateRamDisplay(usedMib);
      }
    }

    if (info.generating || state.generating) {
      setStatus("busy", "Streaming");
    } else if (st === "ready") {
      setStatus("ready", "Live");
    } else if (st === "loading" || st === "planning") {
      setStatus("busy", "Loading model");
    } else if (st === "error") {
      setStatus("error", "Engine error");
    } else {
      setStatus("neutral", "Idle");
    }
    updateComposerButton();
  }

  function applyTokenEvent(ev) {
    if (!ev || typeof ev !== "object") return;
    const wall = Number(ev.wall_ms) || 0;
    const comp = Number(ev.compute_ms) || 0;
    const stall = Number(ev.flash_wait_ms != null ? ev.flash_wait_ms : ev.stall_ms) || 0;
    const readMib = Number(ev.read_mib) || 0;

    if (wall > 0) {
      const tps = 1000 / wall;
      state.turnTokens += 1;
      state.turnWallMs += wall;
      state.turnFlashMib += readMib;
      state.sessionFlashMib += readMib;

      state.tpsHistory.push(tps);
      if (state.tpsHistory.length > 48) state.tpsHistory.shift();

      const avgTps = state.turnWallMs > 0 ? (state.turnTokens * 1000) / state.turnWallMs : tps;

      els.mTps.textContent = tps.toFixed(2) + " tok/s";
      els.mTps.classList.add("is-live");
      els.mFlash.textContent = fmtGiB(state.sessionFlashMib);
      els.xAvgTps.textContent = avgTps.toFixed(2) + " tok/s";
      els.xStepMeta.textContent = "Token " + (ev.step || state.turnTokens) + (ev.steps ? " / " + ev.steps : "");
      els.xReadTok.textContent = readMib > 0 ? (readMib < 10 ? readMib.toFixed(1) : readMib.toFixed(0)) + " MiB/tok" : "0 MiB (cached)";
      els.xComputeMs.textContent = comp.toFixed(0) + " ms";
      els.xStallMs.textContent = stall.toFixed(0) + " ms";
      els.xMajflt.textContent = String(ev.majflt != null ? ev.majflt : 0) + "/tok";

      const totalMs = Math.max(1, comp + stall);
      const compPct = Math.min(100, (comp / totalMs) * 100);
      const stallPct = Math.min(100 - compPct, (stall / totalMs) * 100);
      els.barCompute.style.width = compPct.toFixed(1) + "%";
      els.barStall.style.width = stallPct.toFixed(1) + "%";
      els.xOverlapPct.textContent = compPct.toFixed(0) + "% compute · " + stallPct.toFixed(0) + "% I/O wait";

      if (state.activeAssistant && state.activeAssistant.liveTag) {
        state.activeAssistant.liveTag.textContent =
          tps.toFixed(2) + " tok/s · " + fmtGiB(state.turnFlashMib) + " read";
      }
    }

    if (typeof ev.rss_mib === "number" && ev.rss_mib > 0) {
      updateRamDisplay(ev.rss_mib);
    }

    const occ = wall > 0 && typeof ev.cpu_ms === "number" ? Math.min(100, (ev.cpu_ms / (wall * state.cpuThreads)) * 100) : -1;
    const temp = typeof ev.cpu_temp_c === "number" && ev.cpu_temp_c > 0 ? ev.cpu_temp_c : state.lastTempC;
    if (temp > 0) state.lastTempC = temp;
    if (occ >= 0) {
      state.lastCpuPct = occ;
      if (els.barCpu) els.barCpu.style.width = occ.toFixed(1) + "%";
      if (els.xCpuLoad) els.xCpuLoad.textContent = occ.toFixed(0) + "% (" + state.cpuThreads + "T)";
    }
    updateCpuTempCell();

    if (state.xrayOpen) drawSparkline();
  }

  function updateCpuTempCell() {
    const c = state.lastCpuPct;
    const t = state.lastTempC;
    if (c >= 0 && t > 0) {
      els.mCpu.textContent = c.toFixed(0) + "% · " + t.toFixed(1) + "°C";
    } else if (t > 0) {
      els.mCpu.textContent = t.toFixed(1) + "°C";
    } else if (c >= 0) {
      els.mCpu.textContent = c.toFixed(0) + "%";
    }
  }

  function pollAndroidTelemetry() {
    if (!window.AndroidTelemetry || typeof window.AndroidTelemetry.getSnapshot !== "function") return;
    try {
      const snap = JSON.parse(window.AndroidTelemetry.getSnapshot());
      if (!snap || typeof snap !== "object") return;

      const t = (typeof snap.cpu_temp_c === "number" && snap.cpu_temp_c > 0)
        ? snap.cpu_temp_c
        : ((typeof snap.battery_temp_c === "number" && snap.battery_temp_c > 0) ? snap.battery_temp_c : -1);
      if (t > 0) {
        state.lastTempC = t;
        if (els.xTempMeta) {
          const src = snap.cpu_temp_c > 0 ? "SoC" : "Batt";
          els.xTempMeta.textContent = src + " " + t.toFixed(1) + "°C";
        }
      }

      if (typeof snap.cpu_pct === "number" && snap.cpu_pct >= 0) {
        state.lastCpuPct = snap.cpu_pct;
        if (els.barCpu) els.barCpu.style.width = Math.min(100, snap.cpu_pct).toFixed(1) + "%";
        if (els.xCpuLoad) {
          const detail = (typeof snap.big_pct === "number" && snap.big_pct >= 0)
            ? snap.cpu_pct.toFixed(0) + "% (M2 " + snap.big_pct.toFixed(0) + "%)"
            : snap.cpu_pct.toFixed(0) + "%";
          els.xCpuLoad.textContent = detail;
        }
      }

      if (els.xBigMhz && typeof snap.big_mhz === "number" && snap.big_mhz > 0) {
        els.xBigMhz.textContent = snap.big_mhz + " MHz";
      }
      if (els.xLittleMhz && typeof snap.little_mhz === "number" && snap.little_mhz > 0) {
        els.xLittleMhz.textContent = snap.little_mhz + " MHz";
      }
      if (els.xBatt && typeof snap.battery_pct === "number") {
        els.xBatt.textContent = snap.battery_pct + "%" + (snap.charging ? " chg" : "");
      }
      if (els.xSwap && typeof snap.swap_used_mib === "number") {
        els.xSwap.textContent = snap.swap_used_mib + " MiB";
      }
      if (els.xFreeRam && typeof snap.ram_avail_mib === "number") {
        els.xFreeRam.textContent = (snap.ram_avail_mib / 1024).toFixed(2) + " GiB";
      }
      if (typeof snap.ram_used_mib === "number" && snap.ram_used_mib > 0 && !state.generating) {
        updateRamDisplay(snap.ram_used_mib);
      }
      updateCpuTempCell();
    } catch (_) {}
  }

  function applyDoneEvent(sum) {
    if (!sum || typeof sum !== "object") return;
    state.lastSummary = sum;
    els.mTps.classList.remove("is-live");
    if (typeof sum.tok_s === "number" && sum.tok_s > 0) {
      els.mTps.textContent = sum.tok_s.toFixed(2) + " tok/s";
      els.xAvgTps.textContent = sum.tok_s.toFixed(2) + " tok/s";
    }
    if (typeof sum.prefill_tps === "number" && sum.prefill_tps > 0) {
      els.xPrefill.textContent = sum.prefill_tps.toFixed(1) + " tok/s";
    }
    if (typeof sum.majflt_tok === "number" && sum.majflt_tok >= 0) {
      els.xMajflt.textContent = sum.majflt_tok.toFixed(1) + "/tok";
    }
    els.xStepMeta.textContent = sum.cancelled ? "Stopped" : (sum.tokens || state.turnTokens) + " tokens done";

    if (state.activeAssistant) {
      stampAssistantFooter(state.activeAssistant, sum);
    }
  }

  function stampAssistantFooter(handle, sum) {
    if (!handle || !handle.footEl) return;
    handle.footEl.textContent = "";
    const parts = [];
    if (sum.tokens) parts.push(sum.tokens + " tok");
    if (sum.tok_s > 0) parts.push(sum.tok_s.toFixed(2) + " tok/s");
    if (sum.read_mib > 0) parts.push(fmtGiB(sum.read_mib) + " UFS");
    if (sum.prefill_tps > 0) parts.push("prefill " + sum.prefill_tps.toFixed(1) + " tok/s");
    if (sum.flash_wait_s_tok >= 0) parts.push((sum.flash_wait_s_tok * 1000).toFixed(0) + "ms I/O stall");
    if (sum.cancelled) parts.push("stopped");

    for (const text of parts) {
      const pill = document.createElement("span");
      pill.className = "msg-foot-pill tabular";
      pill.textContent = text;
      handle.footEl.appendChild(pill);
    }
  }

  // Safe DOM-based Markdown renderer (zero innerHTML, 100% CSP safe)
  function appendInlineMarkdown(parent, text) {
    const tokenRe = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g;
    let last = 0;
    let m;
    while ((m = tokenRe.exec(text)) !== null) {
      if (m.index > last) {
        parent.appendChild(document.createTextNode(text.slice(last, m.index)));
      }
      const tok = m[0];
      if (tok.startsWith("`")) {
        const code = document.createElement("code");
        code.textContent = tok.slice(1, -1);
        parent.appendChild(code);
      } else if (tok.startsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = tok.slice(2, -2);
        parent.appendChild(strong);
      } else {
        const em = document.createElement("em");
        em.textContent = tok.slice(1, -1);
        parent.appendChild(em);
      }
      last = tokenRe.lastIndex;
    }
    if (last < text.length) {
      parent.appendChild(document.createTextNode(text.slice(last)));
    }
  }

  function renderMarkdownInto(container, text, streaming) {
    container.textContent = "";
    const normalized = (text || "").replace(/\r\n/g, "\n");
    const segments = normalized.split(/```/);

    segments.forEach((seg, idx) => {
      if (idx % 2 === 1) {
        // Fenced code block
        const nl = seg.indexOf("\n");
        const lang = nl >= 0 ? seg.slice(0, nl).trim() : "";
        const codeText = nl >= 0 ? seg.slice(nl + 1) : seg;

        const box = document.createElement("div");
        box.className = "code-block";

        const head = document.createElement("div");
        head.className = "code-head";
        const langEl = document.createElement("span");
        langEl.textContent = lang || "code";
        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "copy-btn";
        copyBtn.textContent = "Copy";
        copyBtn.addEventListener("click", () => {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(codeText).then(() => {
              copyBtn.textContent = "Copied";
              setTimeout(() => { copyBtn.textContent = "Copy"; }, 1200);
            }).catch(() => {});
          }
        });
        head.appendChild(langEl);
        head.appendChild(copyBtn);

        const pre = document.createElement("pre");
        const code = document.createElement("code");
        code.textContent = codeText;
        pre.appendChild(code);

        box.appendChild(head);
        box.appendChild(pre);
        container.appendChild(box);
      } else {
        const blocks = seg.split(/\n{2,}/);
        for (const rawBlock of blocks) {
          const block = rawBlock.trim();
          if (!block) continue;
          const lines = block.split("\n");
          const isUl = lines.every((l) => /^\s*[-*•]\s+/.test(l));
          const isOl = lines.every((l) => /^\s*\d+\.\s+/.test(l));
          if (isUl || isOl) {
            const list = document.createElement(isUl ? "ul" : "ol");
            for (const line of lines) {
              const li = document.createElement("li");
              appendInlineMarkdown(li, line.replace(/^\s*(?:[-*•]|\d+\.)\s+/, ""));
              list.appendChild(li);
            }
            container.appendChild(list);
          } else {
            const p = document.createElement("p");
            lines.forEach((line, li) => {
              if (li > 0) p.appendChild(document.createElement("br"));
              appendInlineMarkdown(p, line);
            });
            container.appendChild(p);
          }
        }
      }
    });

    if (streaming) {
      const cursor = document.createElement("span");
      cursor.className = "stream-cursor";
      cursor.setAttribute("aria-hidden", "true");
      const lastChild = container.lastElementChild;
      if (lastChild && lastChild.tagName === "P") {
        lastChild.appendChild(cursor);
      } else {
        container.appendChild(cursor);
      }
    }
  }

  function maybeScrollBottom() {
    if (!state.stickToBottom) return;
    els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
  }

  function appendUserMessage(text) {
    const wrap = document.createElement("article");
    wrap.className = "msg msg-user";
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = text;
    wrap.appendChild(bubble);
    els.messagesEl.appendChild(wrap);
    state.stickToBottom = true;
    maybeScrollBottom();
  }

  function createAssistantMessage() {
    const wrap = document.createElement("article");
    wrap.className = "msg msg-assistant";

    const head = document.createElement("div");
    head.className = "msg-head";

    const author = document.createElement("span");
    author.className = "msg-author";
    const chip = document.createElement("span");
    chip.className = "author-chip";
    chip.textContent = "Q4";
    const name = document.createElement("span");
    name.textContent = "Qwen4-35B-A3B";
    author.appendChild(chip);
    author.appendChild(name);

    const liveTag = document.createElement("span");
    liveTag.className = "msg-live-tag";
    liveTag.textContent = "Prefilling prompt...";

    head.appendChild(author);
    head.appendChild(liveTag);

    const thinkBox = document.createElement("details");
    thinkBox.className = "think-box";
    thinkBox.hidden = true;
    const thinkSummary = document.createElement("summary");
    thinkSummary.textContent = "Reasoning trace";
    const thinkBody = document.createElement("div");
    thinkBody.className = "think-body";
    thinkBox.appendChild(thinkSummary);
    thinkBox.appendChild(thinkBody);

    const body = document.createElement("div");
    body.className = "msg-body";
    renderMarkdownInto(body, "", true);

    const foot = document.createElement("div");
    foot.className = "msg-foot";

    wrap.appendChild(head);
    wrap.appendChild(thinkBox);
    wrap.appendChild(body);
    wrap.appendChild(foot);
    els.messagesEl.appendChild(wrap);
    maybeScrollBottom();

    return {
      wrap,
      liveTag,
      thinkBox,
      thinkSummary,
      thinkBody,
      bodyEl: body,
      footEl: foot,
      content: "",
      reasoning: ""
    };
  }

  async function stopGeneration() {
    if (!state.generating) return;
    if (state.abortController) {
      state.abortController.abort();
    }
    try {
      await fetch("/api/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}"
      });
    } catch (_) {}
  }

  async function sendPrompt(rawText) {
    const text = (rawText || "").trim();
    if (!text || state.generating || state.serverState !== "ready") return;

    state.messages.push({ role: "user", content: text });
    updateMsgCounter();
    appendUserMessage(text);

    els.promptInput.value = "";
    autoResizeInput();

    const handle = createAssistantMessage();
    state.activeAssistant = handle;
    state.generating = true;
    state.turnTokens = 0;
    state.turnWallMs = 0;
    state.turnFlashMib = 0;
    state.lastSummary = null;
    state.abortController = new AbortController();

    setStatus("busy", "Prefilling");
    updateComposerButton();

    try {
      const res = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.abortController.signal,
        body: JSON.stringify({
          messages: state.messages,
          stream: true,
          max_tokens: BUDGETS[state.budgetIndex],
          temperature: 0.6,
          think: state.think
        })
      });

      if (!res.ok || !res.body) {
        let errMsg = "Request failed (" + res.status + ")";
        try {
          const j = await res.json();
          if (j && j.error) errMsg = typeof j.error === "string" ? j.error : j.error.message || errMsg;
        } catch (_) {}
        throw new Error(errMsg);
      }

      setStatus("busy", "Streaming");
      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buf = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });

        let nl;
        while ((nl = buf.indexOf("\n")) !== -1) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (!payload || payload === "[DONE]") continue;

          let chunk;
          try {
            chunk = JSON.parse(payload);
          } catch (_) {
            continue;
          }

          if (chunk.error) {
            throw new Error(chunk.error.message || "Stream error");
          }

          const delta = chunk.choices && chunk.choices[0] && chunk.choices[0].delta;
          if (!delta) continue;

          if (typeof delta.reasoning_content === "string" && delta.reasoning_content.length > 0) {
            handle.reasoning += delta.reasoning_content;
            handle.thinkBox.hidden = false;
            handle.thinkBox.open = true;
            handle.thinkBody.textContent = handle.reasoning;
            handle.thinkSummary.textContent = "Reasoning trace (" + handle.reasoning.length + " chars)";
            maybeScrollBottom();
          }

          if (typeof delta.content === "string" && delta.content.length > 0) {
            if (handle.thinkBox.open && handle.content.length === 0) {
              handle.thinkBox.open = false;
            }
            handle.content += delta.content;
            renderMarkdownInto(handle.bodyEl, handle.content, true);
            maybeScrollBottom();
          }
        }
      }

      renderMarkdownInto(handle.bodyEl, handle.content || "(empty response)", false);
      handle.liveTag.textContent = "";

      if (handle.content) {
        state.messages.push({ role: "assistant", content: handle.content });
        updateMsgCounter();
      }
      if (!state.lastSummary && state.turnTokens > 0 && state.turnWallMs > 0) {
        stampAssistantFooter(handle, {
          tokens: state.turnTokens,
          tok_s: (state.turnTokens * 1000) / state.turnWallMs,
          read_mib: state.turnFlashMib
        });
      }
    } catch (err) {
      const aborted = err && err.name === "AbortError";
      if (aborted) {
        renderMarkdownInto(handle.bodyEl, handle.content || "(stopped)", false);
        handle.liveTag.textContent = "Stopped";
        if (handle.content) {
          state.messages.push({ role: "assistant", content: handle.content });
          updateMsgCounter();
        }
      } else {
        handle.bodyEl.classList.add("msg-error");
        handle.bodyEl.textContent = err && err.message ? err.message : "Failed to reach Galaxy S8 engine.";
        handle.liveTag.textContent = "Error";
      }
    } finally {
      state.generating = false;
      state.abortController = null;
      els.mTps.classList.remove("is-live");
      setStatus(state.serverState === "ready" ? "ready" : "neutral", state.serverState === "ready" ? "Live" : "Idle");
      updateComposerButton();
      maybeScrollBottom();
    }
  }

  function autoResizeInput() {
    const ta = els.promptInput;
    ta.style.height = "auto";
    ta.style.height = Math.min(ta.scrollHeight, 116) + "px";
  }

  function connectEvents() {
    fetch("/api/info")
      .then((r) => (r.ok ? r.json() : null))
      .then((info) => { if (info) applyStateEvent(info); })
      .catch(() => setStatus("error", "Offline"));

    const es = new EventSource("/api/events");
    es.addEventListener("state", (e) => {
      try { applyStateEvent(JSON.parse(e.data)); } catch (_) {}
    });
    es.addEventListener("token", (e) => {
      try { applyTokenEvent(JSON.parse(e.data)); } catch (_) {}
    });
    es.addEventListener("done", (e) => {
      try { applyDoneEvent(JSON.parse(e.data)); } catch (_) {}
    });
    es.onerror = () => {
      if (!state.generating) setStatus("error", "Reconnecting");
    };
  }

  // Event wiring
  els.btnXray.addEventListener("click", () => toggleXray());
  els.telemetryStrip.addEventListener("click", () => toggleXray());

  els.btnNewChat.addEventListener("click", () => {
    if (state.generating) stopGeneration();
    state.messages = [];
    state.activeAssistant = null;
    els.messagesEl.textContent = "";
    updateMsgCounter();
    els.promptInput.focus();
  });

  els.btnThink.addEventListener("click", () => {
    state.think = !state.think;
    els.btnThink.setAttribute("aria-pressed", String(state.think));
    els.thinkLabel.textContent = state.think ? "Think: On" : "Think: Off";
  });

  els.btnBudget.addEventListener("click", () => {
    state.budgetIndex = (state.budgetIndex + 1) % BUDGETS.length;
    els.budgetLabel.textContent = BUDGETS[state.budgetIndex] + " tok";
  });

  els.demoPrompts.addEventListener("click", (e) => {
    const card = e.target.closest(".prompt-card");
    if (!card) return;
    const p = card.getAttribute("data-prompt");
    if (p) sendPrompt(p);
  });

  els.promptInput.addEventListener("input", autoResizeInput);
  els.promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!state.generating) sendPrompt(els.promptInput.value);
    }
  });

  els.composerForm.addEventListener("submit", (e) => {
    e.preventDefault();
    if (!state.generating) sendPrompt(els.promptInput.value);
  });

  els.btnSend.addEventListener("click", (e) => {
    if (state.generating) {
      e.preventDefault();
      stopGeneration();
    }
  });

  els.chatScroll.addEventListener("scroll", () => {
    const el = els.chatScroll;
    state.stickToBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 64;
  }, { passive: true });

  window.addEventListener("resize", () => {
    if (state.xrayOpen) drawSparkline();
  });

  updateMsgCounter();
  updateComposerButton();
  connectEvents();
  pollAndroidTelemetry();
  setInterval(pollAndroidTelemetry, 1000);
})();
