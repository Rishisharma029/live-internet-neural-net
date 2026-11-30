(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    tel: null,
    visMode: "graph",      // graph | attention | layers
    attnBlock: "block1",   // block1 | block2
    lastStep: -1,
    stepAnimStart: 0,
    stepAnimDur: 180,
    hitNodes: [],
    hitAttnCells: [],
    chartPoints: [],
    netHover: null,
    chartHoverX: null,
    lastAutoPredictStep: -1,
    lastAutoPredictAt: 0,
    predictInFlight: false,
  };

  // --- Utilities ---
  function fmtNum(n) {
    return Number(n || 0).toLocaleString("en-US");
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function timeAgo(ts) {
    if (!ts) return "";
    const diff = Math.max(0, Math.floor(Date.now() / 1000 - ts));
    if (diff < 60) return `${diff}s ago`;
    if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
    return `${Math.floor(diff / 3600)}h ago`;
  }

  function resizeCanvas(canvas, wrap) {
    const rect = wrap.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(10, Math.floor(rect.width));
    const h = Math.max(10, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  async function apiPost(path, body) {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return res.json();
  }

  // --- Controls Wiring ---
  document.querySelectorAll("[data-speed]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const speed = btn.dataset.speed;
      document.querySelectorAll("[data-speed]").forEach((b) => b.classList.toggle("active", b === btn));
      await apiPost("/api/control", { action: "speed", value: speed });
    });
  });

  $("lrSelect").addEventListener("change", async (e) => {
    await apiPost("/api/control", { action: "lr", value: parseFloat(e.target.value) });
  });

  $("toggleRunBtn").addEventListener("click", async () => {
    const nextRun = state.tel ? !state.tel.running : true;
    await apiPost("/api/control", { action: "toggle_run", value: nextRun });
  });

  $("stepBtn").addEventListener("click", async () => {
    await apiPost("/api/control", { action: "step" });
  });

  $("resetBtn").addEventListener("click", async () => {
    const data = await apiPost("/api/control", { action: "reset" });
    if (data.state) applyTelemetry(data.state);
  });

  $("autoCrawlCheck").addEventListener("change", async (e) => {
    await apiPost("/api/control", { action: "auto_crawl", value: e.target.checked });
  });

  $("sourceModeSelect").addEventListener("change", async (e) => {
    await apiPost("/api/control", { action: "source_mode", value: e.target.value });
  });

  $("fetchNowBtn").addEventListener("click", async () => {
    $("crawlerStatusText").textContent = "Fetching live webpage...";
    await apiPost("/api/control", { action: "fetch_now" });
  });

  $("crawlForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = $("crawlInput");
    const q = input.value.trim();
    if (!q) return;
    $("crawlerStatusText").textContent = `Queueing: ${q}`;
    await apiPost("/api/crawl", { query: q });
    input.value = "";
  });

  $("visTabGroup").querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.visMode = btn.dataset.vis;
      $("visTabGroup").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      $("attnBlockGroup").classList.toggle("hidden", state.visMode !== "attention");
      $("graphLegend").classList.toggle("hidden", state.visMode !== "graph");
      hideTooltip($("netTooltip"));
    });
  });

  $("attnBlockGroup").querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.attnBlock = btn.dataset.block;
      $("attnBlockGroup").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  $("promptForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runPredict();
  });

  async function runPredict() {
    if (state.predictInFlight) return;
    const prompt = $("promptInput").value || "The ";
    state.predictInFlight = true;
    try {
      const res = await apiPost("/api/predict", { prompt, temperature: 0.78, max_new_tokens: 110 });
      renderPredictionLab(res);
    } catch (_) {
      // ignore transient errors
    } finally {
      state.predictInFlight = false;
    }
  }

  function renderPredictionLab(res) {
    const outEl = $("genOutput");
    outEl.innerHTML = `<span class="gen-prompt">${escapeHtml(res.prompt)}</span><span class="gen-cont">${escapeHtml(res.completion)}</span>`;

    const barsEl = $("promptNextBars");
    barsEl.innerHTML = (res.top_next || []).slice(0, 5).map((item) => {
      const pct = (item.prob * 100).toFixed(1);
      return `
        <div class="pred-row">
          <span class="pred-char">${escapeHtml(item.char)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, item.prob * 100)}%"></div></div>
          <span class="pred-pct">${pct}%</span>
        </div>
      `;
    }).join("");
  }

  // --- Telemetry Application ---
  function applyTelemetry(tel) {
    state.tel = tel;
    if (tel.step !== state.lastStep) {
      state.lastStep = tel.step;
      state.stepAnimStart = performance.now();
      state.stepAnimDur = tel.speed_mode === "step" ? 850 : tel.speed_mode === "slow" ? 200 : 140;
    }

    // Header state
    const dot = $("statusDot");
    const statusText = $("statusText");
    if (!tel.active_doc) {
      dot.className = "status-dot";
      statusText.textContent = "Fetching web";
    } else if (tel.running) {
      dot.className = "status-dot active";
      statusText.textContent = `Training · ${tel.step_ms.toFixed(1)} ms/step`;
    } else {
      dot.className = "status-dot paused";
      statusText.textContent = "Paused";
    }

    $("toggleRunLabel").textContent = tel.running ? "Pause" : "Resume";
    $("runIcon").innerHTML = tel.running
      ? '<rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/>'
      : '<polygon points="6 4 20 12 6 20 6 4"/>';

    document.querySelectorAll("[data-speed]").forEach((b) => {
      b.classList.toggle("active", b.dataset.speed === tel.speed_mode);
    });

    // Stats row
    const emaLoss = Number(tel.ema_loss || 4.585);
    const initLoss = Number(tel.initial_loss || 4.585);
    const lossDiff = emaLoss - initLoss;
    $("statLoss").textContent = emaLoss.toFixed(3);
    const deltaEl = $("statLossDelta");
    deltaEl.textContent = tel.step > 0 ? `${lossDiff <= 0 ? "" : "+"}${lossDiff.toFixed(3)} vs start` : "Random baseline 4.585";
    deltaEl.classList.toggle("good", lossDiff < -0.15);

    $("statPpl").textContent = Number(tel.perplexity || 98).toFixed(1);
    $("statAcc").textContent = `${Number(tel.ema_acc || 0).toFixed(1)}%`;
    $("statStep").textContent = fmtNum(tel.step);
    $("statStepMeta").textContent = `${fmtNum(tel.tokens_seen)} tokens seen`;
    $("archMeta").textContent = `${fmtNum(tel.param_count)} params · 2 Transformer blocks`;

    // Left rail: Crawler + Active document
    const cr = tel.crawler || {};
    $("crawlMeta").textContent = `${cr.total_pages || 0} pages`;
    $("totalCharsMeta").textContent = `${fmtNum(cr.total_chars || 0)} chars`;
    $("autoCrawlCheck").checked = Boolean(cr.auto_crawl);
    $("sourceModeSelect").value = cr.source_mode || "mixed";

    const ev0 = cr.events && cr.events[0];
    $("crawlerStatusText").textContent = ev0 ? `${ev0.status}: ${ev0.detail}` : (cr.status || "Ready");

    if (tel.active_doc) {
      $("activeDocDomain").textContent = tel.active_doc.domain;
      const titleLink = $("activeDocTitle");
      titleLink.textContent = tel.active_doc.title;
      titleLink.href = tel.active_doc.url;
      const ctxWin = tel.context_window || "";
      $("contextBox").innerHTML = `${escapeHtml(ctxWin)}<span class="ctx-target">${escapeHtml(tel.target_char)}</span>`;
    }

    const docs = cr.docs || [];
    $("docList").innerHTML = docs.map((d) => `
      <a class="doc-item" href="${escapeHtml(d.url)}" target="_blank" rel="noopener">
        <div class="doc-item-title">${escapeHtml(d.title)}</div>
        <div class="doc-item-meta">
          <span>${escapeHtml(d.domain)}</span>
          <span>${fmtNum(d.chars)} chars · ${timeAgo(d.fetched_at)}</span>
        </div>
      </a>
    `).join("");

    // Right rail: Live Predictions & Snapshots
    $("predTargetMeta").textContent = tel.target_char ? `Target: ${tel.target_char}` : "Target: --";
    const preds = tel.top_preds || [];
    if (preds.length) {
      $("livePredList").innerHTML = preds.slice(0, 6).map((p) => {
        const pct = (p.prob * 100).toFixed(1);
        return `
          <div class="pred-row">
            <span class="pred-char ${p.is_target ? "target" : ""}">${escapeHtml(p.char)}</span>
            <div class="bar-track"><div class="bar-fill ${p.is_target ? "target" : ""}" style="width:${Math.min(100, p.prob * 100)}%"></div></div>
            <span class="pred-pct">${pct}%</span>
          </div>
        `;
      }).join("");
    }

    const snaps = tel.snapshots || [];
    if (snaps.length) {
      $("snapshotList").innerHTML = snaps.map((s) => `
        <div class="snapshot-item">
          <div class="snapshot-item-head">
            <span>Step ${fmtNum(s.step)} · loss ${Number(s.loss).toFixed(3)}</span>
            <span>${escapeHtml(s.topic)}</span>
          </div>
          <div class="snapshot-out"><span class="gen-prompt">${escapeHtml(s.prompt)}</span>${escapeHtml(s.output)}</div>
        </div>
      `).join("");
    }

    // Periodic automatic prompt lab update
    const now = performance.now();
    if (
      $("autoTestCheck").checked &&
      tel.step > 0 &&
      tel.step !== state.lastAutoPredictStep &&
      now - state.lastAutoPredictAt > 3000
    ) {
      state.lastAutoPredictStep = tel.step;
      state.lastAutoPredictAt = now;
      runPredict();
    }

    drawChart();
  }

  // --- Phase Indicator ---
  function updatePhaseRail(p, active) {
    const phaseEls = document.querySelectorAll(".phase-step");
    let phase = "";
    if (active) {
      if (p < 0.40) phase = "forward";
      else if (p < 0.56) phase = "loss";
      else if (p < 0.88) phase = "backward";
      else phase = "update";
    }
    phaseEls.forEach((el) => {
      el.classList.remove("on-fwd", "on-loss", "on-bwd", "on-upd");
      if (el.dataset.phase === phase) {
        el.classList.add(
          phase === "forward" ? "on-fwd" :
          phase === "loss" ? "on-loss" :
          phase === "backward" ? "on-bwd" : "on-upd"
        );
      }
    });
    return phase;
  }

  // --- Canvas 1: Live Neural Network ---
  function drawNetworkScene(now) {
    const { ctx, w, h } = resizeCanvas($("netCanvas"), $("netCanvasWrap"));
    ctx.clearRect(0, 0, w, h);

    const tel = state.tel;
    if (!tel || !tel.nodes || !tel.nodes.emb) {
      ctx.fillStyle = "#85858b";
      ctx.font = '13px "Inter", sans-serif';
      ctx.textAlign = "center";
      ctx.fillText("Fetching live internet pages to begin PyTorch training...", w / 2, h / 2);
      updatePhaseRail(0, false);
      return;
    }

    const rawP = Math.min(1, Math.max(0, (now - state.stepAnimStart) / Math.max(1, state.stepAnimDur)));
    const phase = updatePhaseRail(rawP, tel.step > 0);

    if (state.visMode === "attention") {
      drawAttentionView(ctx, w, h, tel);
      return;
    }
    if (state.visMode === "layers") {
      drawLayerStatsView(ctx, w, h, tel);
      return;
    }

    drawGraphView(ctx, w, h, tel, rawP, phase);
  }

  function drawGraphView(ctx, w, h, tel, p, phase) {
    const padX = 56;
    const padTop = 36;
    const padBot = 52;
    const usableW = w - padX * 2;
    const usableH = h - padTop - padBot;

    const layers = [
      { key: "input", title: "Context", count: (tel.input_tail || []).length || 8 },
      { key: "emb", title: "Embed", count: 16 },
      { key: "attn1", title: "Attn 1", count: 16 },
      { key: "mlp1", title: "MLP 1", count: 16 },
      { key: "attn2", title: "Attn 2", count: 16 },
      { key: "mlp2", title: "MLP 2", count: 16 },
      { key: "output", title: "Next char", count: (tel.top_preds || []).length || 8 },
    ];

    const colXs = layers.map((_, idx) => padX + (usableW * idx) / (layers.length - 1));
    const positions = [];
    const hitNodes = [];

    layers.forEach((layer, colIdx) => {
      const pts = [];
      const n = layer.count;
      const spanH = n <= 8 ? usableH * 0.72 : usableH;
      const startY = padTop + (usableH - spanH) / 2;
      for (let i = 0; i < n; i++) {
        const y = n === 1 ? padTop + usableH / 2 : startY + (spanH * i) / (n - 1);
        pts.push({ x: colXs[colIdx], y });
      }
      positions.push(pts);
    });

    // Helper for layer gradient norm lookup
    const statMap = {};
    (tel.layer_stats || []).forEach((s) => { statMap[s.name] = s; });

    // Signal wave positions (0..6)
    const fwdFrontier = p < 0.40 ? (p / 0.40) * 6 : -1;
    const bwdFrontier = (p >= 0.56 && p < 0.88) ? 6 - ((p - 0.56) / 0.32) * 5 : -1;

    // 1. Input -> Embed connections (context coupling)
    const inPts = positions[0];
    const embPts = positions[1];
    const embActs = tel.nodes.emb.acts;
    ctx.lineWidth = 1;
    for (let i = 0; i < inPts.length; i++) {
      for (let j = 0; j < embPts.length; j += 2) {
        const strength = Math.min(1, Math.abs(embActs[j] || 0) * 0.8);
        const pulse = fwdFrontier >= 0 && fwdFrontier <= 1.3 ? 0.22 : 0;
        ctx.strokeStyle = `rgba(59, 130, 246, ${0.06 + strength * 0.14 + pulse})`;
        ctx.beginPath();
        ctx.moveTo(inPts[i].x, inPts[i].y);
        ctx.lineTo(embPts[j].x, embPts[j].y);
        ctx.stroke();
      }
    }

    // 2. Real PyTorch weighted edges between consecutive hidden & output layers
    const edgeSpecs = [
      { key: "emb_attn1", c1: 1, c2: 2, srcKey: "emb", dstKey: "attn1" },
      { key: "attn1_mlp1", c1: 2, c2: 3, srcKey: "attn1", dstKey: "mlp1" },
      { key: "mlp1_attn2", c1: 3, c2: 4, srcKey: "mlp1", dstKey: "attn2" },
      { key: "attn2_mlp2", c1: 4, c2: 5, srcKey: "attn2", dstKey: "mlp2" },
      { key: "mlp2_out", c1: 5, c2: 6, srcKey: "mlp2", dstKey: null },
    ];

    edgeSpecs.forEach((spec) => {
      const mat = (tel.edges || {})[spec.key];
      if (!mat) return;
      const ptsA = positions[spec.c1];
      const ptsB = positions[spec.c2];
      const srcActs = (tel.nodes[spec.srcKey] || {}).acts || [];
      const dstGrads = spec.dstKey ? ((tel.nodes[spec.dstKey] || {}).grads || []) : [];

      const fwdActive = fwdFrontier >= spec.c1 - 0.3 && fwdFrontier <= spec.c2 + 0.3;
      const bwdActive = bwdFrontier >= spec.c1 - 0.3 && bwdFrontier <= spec.c2 + 0.3;

      for (let j = 0; j < mat.length && j < ptsB.length; j++) {
        const row = mat[j];
        for (let i = 0; i < row.length && i < ptsA.length; i++) {
          const wVal = row[i];
          const absW = Math.abs(wVal);
          if (absW < 0.018) continue; // prune near-zero lines for clarity

          const normW = Math.min(1, absW * 5.5);
          const actBoost = Math.min(0.35, Math.abs(srcActs[i] || 0) * 0.2);
          let alpha = 0.06 + normW * 0.28 + actBoost * 0.3;
          let color = wVal >= 0 ? `rgba(76, 195, 138, ${alpha})` : `rgba(229, 72, 77, ${alpha})`;
          let lw = 0.6 + normW * 1.4;

          if (fwdActive && normW > 0.35) {
            color = `rgba(59, 130, 246, ${Math.min(0.75, alpha + 0.28)})`;
            lw += 0.4;
          } else if (bwdActive && (Math.abs(dstGrads[j] || 0) > 0.002 || normW > 0.4)) {
            color = `rgba(245, 158, 11, ${Math.min(0.75, alpha + 0.26)})`;
            lw += 0.35;
          }

          ctx.strokeStyle = color;
          ctx.lineWidth = lw;
          ctx.beginPath();
          ctx.moveTo(ptsA[i].x, ptsA[i].y);
          ctx.lineTo(ptsB[j].x, ptsB[j].y);
          ctx.stroke();

          // Travelling forward/backward pulse bead on strongest active paths
          if (normW > 0.55 && (fwdActive || bwdActive)) {
            const t = fwdActive
              ? Math.max(0, Math.min(1, fwdFrontier - spec.c1))
              : Math.max(0, Math.min(1, bwdFrontier - spec.c1));
            const px = ptsA[i].x + (ptsB[j].x - ptsA[i].x) * t;
            const py = ptsA[i].y + (ptsB[j].y - ptsA[i].y) * t;
            ctx.fillStyle = fwdActive ? "#3b82f6" : "#f59e0b";
            ctx.beginPath();
            ctx.arc(px, py, 1.8, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    });

    // 3. Draw Neurons & Column Headers + Gradient Bars
    const inputChars = tel.input_tail || [];
    const topPreds = tel.top_preds || [];

    layers.forEach((layer, colIdx) => {
      const pts = positions[colIdx];
      const cx = colXs[colIdx];

      // Column header
      ctx.fillStyle = phase === "update" ? "#ededed" : "#a1a1a6";
      ctx.font = '500 11px "Inter", sans-serif';
      ctx.textAlign = "center";
      ctx.fillText(layer.title, cx, 20);

      if (layer.key === "input") {
        pts.forEach((pt, i) => {
          const ch = inputChars[i] || "";
          const isLast = i === pts.length - 1;
          ctx.fillStyle = isLast ? "#232325" : "#19191b";
          ctx.strokeStyle = isLast ? "#3b82f6" : "rgba(237,237,237,0.16)";
          ctx.lineWidth = 1.2;
          roundRect(ctx, pt.x - 19, pt.y - 11, 38, 22, 5);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = "#ededed";
          ctx.font = '11px "JetBrains Mono", monospace';
          ctx.textBaseline = "middle";
          ctx.fillText(ch === "space" ? "spc" : ch, pt.x, pt.y + 0.5);
          ctx.textBaseline = "alphabetic";
          hitNodes.push({
            x: pt.x, y: pt.y, r: 16,
            lines: [`Input token [t-${pts.length - 1 - i}]`, `Char: ${ch}`],
          });
        });
        return;
      }

      if (layer.key === "output") {
        pts.forEach((pt, i) => {
          const pred = topPreds[i];
          if (!pred) return;
          const pct = (pred.prob * 100).toFixed(1);
          const isTgt = pred.is_target;
          ctx.fillStyle = isTgt ? "rgba(76, 195, 138, 0.16)" : "#19191b";
          ctx.strokeStyle = isTgt ? "#4cc38a" : (i === 0 ? "#3b82f6" : "rgba(237,237,237,0.16)");
          ctx.lineWidth = isTgt || i === 0 ? 1.5 : 1;
          roundRect(ctx, pt.x - 32, pt.y - 11, 64, 22, 5);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = isTgt ? "#4cc38a" : "#ededed";
          ctx.font = '11px "JetBrains Mono", monospace';
          ctx.textBaseline = "middle";
          const lbl = pred.char === "space" ? "spc" : pred.char;
          ctx.fillText(`${lbl} ${pct}%`, pt.x, pt.y + 0.5);
          ctx.textBaseline = "alphabetic";
          hitNodes.push({
            x: pt.x, y: pt.y, r: 22,
            lines: [
              `Candidate: '${pred.char}'${isTgt ? " (Target)" : ""}`,
              `Softmax prob: ${pct}%`,
            ],
          });
        });
        return;
      }

      // Hidden neural units
      const nodeData = tel.nodes[layer.key] || { acts: [], grads: [] };
      const acts = nodeData.acts || [];
      const grads = nodeData.grads || [];

      const isFwdHit = Math.abs(fwdFrontier - colIdx) < 0.7;
      const isBwdHit = Math.abs(bwdFrontier - colIdx) < 0.7;

      pts.forEach((pt, i) => {
        const act = acts[i] || 0;
        const grad = grads[i] || 0;
        const mag = Math.min(1, Math.abs(act) * 0.7);
        const gMag = Math.min(1, Math.abs(grad) * 28);

        ctx.fillStyle = act >= 0
          ? `rgba(76, 195, 138, ${0.15 + mag * 0.75})`
          : `rgba(229, 72, 77, ${0.15 + mag * 0.75})`;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 6.2, 0, Math.PI * 2);
        ctx.fill();

        ctx.lineWidth = isBwdHit && gMag > 0.15 ? 2 : 1.2;
        ctx.strokeStyle = isBwdHit || gMag > 0.35
          ? `rgba(245, 158, 11, ${0.35 + gMag * 0.65})`
          : isFwdHit
            ? "#3b82f6"
            : "rgba(237, 237, 237, 0.22)";
        ctx.stroke();

        hitNodes.push({
          x: pt.x, y: pt.y, r: 10,
          lines: [
            `${layer.title} · ch[${i * 4}]`,
            `Act: ${act >= 0 ? "+" : ""}${act.toFixed(4)}`,
            `Grad ∂L/∂a: ${grad >= 0 ? "+" : ""}${grad.toFixed(5)}`,
          ],
        });
      });

      // Layer gradient norm indicator beneath column
      const statNameMap = {
        emb: "Token Emb",
        attn1: "Attn 1",
        mlp1: "MLP 1",
        attn2: "Attn 2",
        mlp2: "MLP 2",
      };
      const st = statMap[statNameMap[layer.key]];
      if (st) {
        const gRatio = Math.min(1, st.grad_norm / 1.0);
        const barW = 46;
        ctx.fillStyle = "rgba(237,237,237,0.08)";
        roundRect(ctx, cx - barW / 2, h - 28, barW, 4, 2);
        ctx.fill();

        ctx.fillStyle = "#f59e0b";
        roundRect(ctx, cx - barW / 2, h - 28, Math.max(2, barW * gRatio), 4, 2);
        ctx.fill();

        ctx.fillStyle = "#85858b";
        ctx.font = '10px "JetBrains Mono", monospace';
        ctx.fillText(`∇ ${st.grad_norm.toFixed(3)}`, cx, h - 10);
      }
    });

    state.hitNodes = hitNodes;
    state.hitAttnCells = [];
  }

  function drawAttentionView(ctx, w, h, tel) {
    state.hitNodes = [];
    const attn = tel.attention || {};
    const heads = attn[state.attnBlock];
    const chars = attn.chars || [];
    if (!heads || !chars.length) {
      ctx.fillStyle = "#85858b";
      ctx.font = '13px "Inter", sans-serif';
      ctx.textAlign = "center";
      ctx.fillText("Waiting for attention tensor capture...", w / 2, h / 2);
      return;
    }

    const cells = [];
    const nHeads = Math.min(4, heads.length);
    const pad = 16;
    const gap = 18;
    const headW = (w - pad * 2 - gap * (nHeads - 1)) / nHeads;
    const nTok = chars.length;
    const labelPad = 24;
    const gridSide = Math.min(headW - labelPad, h - 68);
    const cellSz = gridSide / nTok;

    for (let hd = 0; hd < nHeads; hd++) {
      const gx = pad + hd * (headW + gap) + labelPad;
      const gy = 42;
      const mat = heads[hd];

      ctx.fillStyle = "#ededed";
      ctx.font = '500 12px "Inter", sans-serif';
      ctx.textAlign = "left";
      ctx.fillText(`${state.attnBlock === "block1" ? "Block 1" : "Block 2"} · Head ${hd + 1}`, gx, 22);

      for (let q = 0; q < nTok; q++) {
        // Y axis query char
        const qChar = chars[q] === "space" ? "·" : chars[q];
        ctx.fillStyle = "#85858b";
        ctx.font = '10px "JetBrains Mono", monospace';
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(qChar, gx - 5, gy + q * cellSz + cellSz / 2);

        for (let k = 0; k < nTok; k++) {
          const cx = gx + k * cellSz;
          const cy = gy + q * cellSz;
          if (k > q) {
            ctx.fillStyle = "rgba(255,255,255,0.015)";
            ctx.fillRect(cx, cy, cellSz - 1, cellSz - 1);
            continue;
          }
          const val = (mat[q] && mat[q][k]) || 0;
          ctx.fillStyle = `rgba(59, 130, 246, ${Math.min(1, 0.08 + val * 1.4)})`;
          ctx.fillRect(cx, cy, cellSz - 1, cellSz - 1);
          cells.push({
            x: cx, y: cy, s: cellSz,
            lines: [
              `Head ${hd + 1} (${state.attnBlock})`,
              `Query '${chars[q]}' → Key '${chars[k]}'`,
              `Attention weight: ${(val * 100).toFixed(1)}%`,
            ],
          });
        }
      }

      // X axis key chars
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillStyle = "#85858b";
      for (let k = 0; k < nTok; k++) {
        const kChar = chars[k] === "space" ? "·" : chars[k];
        ctx.fillText(kChar, gx + k * cellSz + cellSz / 2, gy + nTok * cellSz + 5);
      }
      ctx.textBaseline = "alphabetic";
    }

    state.hitAttnCells = cells;
  }

  function drawLayerStatsView(ctx, w, h, tel) {
    state.hitNodes = [];
    state.hitAttnCells = [];
    const stats = tel.layer_stats || [];
    if (!stats.length) return;

    const padX = 28;
    const startY = 44;
    const rowH = Math.min(54, (h - 60) / stats.length);
    const maxW = Math.max(1, ...stats.map((s) => s.weight_norm));
    const maxG = Math.max(0.05, ...stats.map((s) => s.grad_norm));

    ctx.fillStyle = "#85858b";
    ctx.font = '11px "JetBrains Mono", monospace';
    ctx.textAlign = "left";
    ctx.fillText("Module", padX, 24);
    ctx.fillText("Weight norm ||W||", padX + 190, 24);
    ctx.fillText("Gradient norm ||∇W||", padX + 430, 24);
    ctx.fillText("Update ΔW/W", w - 128, 24);

    stats.forEach((st, idx) => {
      const y = startY + idx * rowH;
      ctx.fillStyle = "#19191b";
      ctx.strokeStyle = "rgba(237,237,237,0.06)";
      ctx.lineWidth = 1;
      roundRect(ctx, padX - 8, y, w - padX * 2 + 16, rowH - 8, 8);
      ctx.fill();
      ctx.stroke();

      const midY = y + (rowH - 8) / 2 + 4;
      ctx.fillStyle = "#ededed";
      ctx.font = '500 13px "Inter", sans-serif';
      ctx.fillText(st.name, padX + 4, midY);

      ctx.fillStyle = "#85858b";
      ctx.font = '11px "JetBrains Mono", monospace';
      ctx.fillText(`[${st.shape.join("×")}]`, padX + 94, midY);

      // Weight bar
      const barMax = Math.max(80, Math.min(180, (w - 580) * 0.45));
      ctx.fillStyle = "#232325";
      roundRect(ctx, padX + 190, midY - 7, barMax, 8, 4);
      ctx.fill();
      ctx.fillStyle = "#3b82f6";
      roundRect(ctx, padX + 190, midY - 7, Math.max(4, (st.weight_norm / maxW) * barMax), 8, 4);
      ctx.fill();
      ctx.fillStyle = "#a1a1a6";
      ctx.fillText(st.weight_norm.toFixed(2), padX + 190 + barMax + 10, midY);

      // Grad bar
      const gx = padX + 430;
      ctx.fillStyle = "#232325";
      roundRect(ctx, gx, midY - 7, barMax, 8, 4);
      ctx.fill();
      ctx.fillStyle = "#f59e0b";
      roundRect(ctx, gx, midY - 7, Math.max(4, (st.grad_norm / maxG) * barMax), 8, 4);
      ctx.fill();
      ctx.fillStyle = "#a1a1a6";
      ctx.fillText(st.grad_norm.toFixed(4), gx + barMax + 10, midY);

      // Update ratio
      ctx.fillStyle = "#4cc38a";
      ctx.fillText(st.update_ratio.toExponential(1), w - 128, midY);
    });
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  // --- Canvas 2: Loss & Accuracy Chart ---
  function drawChart() {
    const { ctx, w, h } = resizeCanvas($("chartCanvas"), $("chartWrap"));
    ctx.clearRect(0, 0, w, h);

    const hist = (state.tel && state.tel.loss_history) || [];
    if (hist.length < 2) {
      ctx.fillStyle = "#85858b";
      ctx.font = '12px "Inter", sans-serif';
      ctx.textAlign = "center";
      ctx.fillText("Collecting training steps for loss & accuracy curves...", w / 2, h / 2);
      return;
    }

    const pad = { l: 46, r: 46, t: 18, b: 28 };
    const cw = w - pad.l - pad.r;
    const ch = h - pad.t - pad.b;

    const maxLoss = Math.max(4.6, ...hist.map((d) => d.loss));
    const minLoss = Math.max(0, Math.min(...hist.map((d) => Math.min(d.loss, d.ema_loss))) - 0.15);
    const lossSpan = Math.max(0.4, maxLoss - minLoss);

    // Muted horizontal grid
    ctx.strokeStyle = "rgba(237, 237, 237, 0.06)";
    ctx.lineWidth = 1;
    ctx.font = '11px "JetBrains Mono", monospace';
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (ch * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();

      const lVal = maxLoss - (lossSpan * i) / 4;
      ctx.fillStyle = "#85858b";
      ctx.textAlign = "right";
      ctx.fillText(lVal.toFixed(2), pad.l - 8, y + 4);

      const accVal = 100 - i * 25;
      ctx.textAlign = "left";
      ctx.fillText(`${accVal}%`, w - pad.r + 8, y + 4);
    }

    const pts = hist.map((d, idx) => {
      const x = pad.l + (cw * idx) / (hist.length - 1);
      const yRaw = pad.t + ((maxLoss - d.loss) / lossSpan) * ch;
      const yEma = pad.t + ((maxLoss - d.ema_loss) / lossSpan) * ch;
      const yAcc = pad.t + ((100 - d.acc) / 100) * ch;
      return { x, yRaw, yEma, yAcc, data: d };
    });
    state.chartPoints = pts;

    // Raw batch loss
    ctx.strokeStyle = "rgba(161, 161, 166, 0.28)";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    pts.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt.x, pt.yRaw) : ctx.lineTo(pt.x, pt.yRaw)));
    ctx.stroke();

    // Accuracy %
    ctx.strokeStyle = "rgba(76, 195, 138, 0.78)";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    pts.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt.x, pt.yAcc) : ctx.lineTo(pt.x, pt.yAcc)));
    ctx.stroke();
    ctx.setLineDash([]);

    // EMA loss (main accent curve)
    ctx.strokeStyle = "#3b82f6";
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt.x, pt.yEma) : ctx.lineTo(pt.x, pt.yEma)));
    ctx.stroke();

    // Step labels on X axis
    ctx.fillStyle = "#85858b";
    ctx.textAlign = "left";
    ctx.fillText(`step ${hist[0].step}`, pad.l, h - 8);
    ctx.textAlign = "right";
    ctx.fillText(`step ${hist[hist.length - 1].step}`, w - pad.r, h - 8);

    // Interactive crosshair
    if (state.chartHoverX !== null) {
      let nearest = pts[0];
      let bestDist = Infinity;
      for (const pt of pts) {
        const dist = Math.abs(pt.x - state.chartHoverX);
        if (dist < bestDist) {
          bestDist = dist;
          nearest = pt;
        }
      }
      if (nearest && bestDist < 36) {
        ctx.strokeStyle = "rgba(237, 237, 237, 0.2)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(nearest.x, pad.t);
        ctx.lineTo(nearest.x, h - pad.b);
        ctx.stroke();

        ctx.fillStyle = "#3b82f6";
        ctx.beginPath();
        ctx.arc(nearest.x, nearest.yEma, 3.5, 0, Math.PI * 2);
        ctx.fill();

        const tip = $("chartTooltip");
        tip.innerHTML = [
          `Step ${fmtNum(nearest.data.step)}`,
          `EMA loss: ${nearest.data.ema_loss.toFixed(3)}`,
          `Batch loss: ${nearest.data.loss.toFixed(3)}`,
          `Accuracy: ${nearest.data.acc.toFixed(1)}%`,
        ].join("<br>");
        tip.classList.remove("hidden");
        const tx = Math.min(w - 150, Math.max(12, nearest.x + 12));
        tip.style.left = `${tx}px`;
        tip.style.top = `${Math.max(10, nearest.yEma - 28)}px`;
      } else {
        hideTooltip($("chartTooltip"));
      }
    }
  }

  // --- Hover Tooltips ---
  function showTooltip(el, lines, mx, my, bounds) {
    el.innerHTML = lines.map(escapeHtml).join("<br>");
    el.classList.remove("hidden");
    const left = Math.min(bounds.width - 190, Math.max(8, mx + 12));
    const top = Math.min(bounds.height - 70, Math.max(8, my - 12));
    el.style.left = `${left}px`;
    el.style.top = `${top}px`;
  }

  function hideTooltip(el) {
    el.classList.add("hidden");
  }

  $("netCanvas").addEventListener("mousemove", (e) => {
    const rect = $("netCanvas").getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const tip = $("netTooltip");

    if (state.visMode === "graph") {
      for (const n of state.hitNodes) {
        const dx = mx - n.x;
        const dy = my - n.y;
        if (dx * dx + dy * dy <= n.r * n.r) {
          showTooltip(tip, n.lines, mx, my, rect);
          return;
        }
      }
    } else if (state.visMode === "attention") {
      for (const c of state.hitAttnCells) {
        if (mx >= c.x && mx <= c.x + c.s && my >= c.y && my <= c.y + c.s) {
          showTooltip(tip, c.lines, mx, my, rect);
          return;
        }
      }
    }
    hideTooltip(tip);
  });

  $("netCanvas").addEventListener("mouseleave", () => hideTooltip($("netTooltip")));

  $("chartCanvas").addEventListener("mousemove", (e) => {
    const rect = $("chartCanvas").getBoundingClientRect();
    state.chartHoverX = e.clientX - rect.left;
    drawChart();
  });

  $("chartCanvas").addEventListener("mouseleave", () => {
    state.chartHoverX = null;
    hideTooltip($("chartTooltip"));
    drawChart();
  });

  // --- Animation & WebSocket Loop ---
  function animate(now) {
    drawNetworkScene(now);
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);

  new ResizeObserver(() => drawChart()).observe($("chartWrap"));

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onmessage = (event) => {
      try {
        const payload = JSON.parse(event.data);
        if (payload && payload.type === "telemetry") {
          applyTelemetry(payload);
        }
      } catch (_) {
        // ignore malformed packet
      }
    };
    ws.onclose = () => {
      $("statusDot").className = "status-dot";
      $("statusText").textContent = "Reconnecting";
      setTimeout(connectWS, 1500);
    };
  }

  fetch("/api/state")
    .then((r) => r.json())
    .then((d) => applyTelemetry(d))
    .catch(() => {});

  connectWS();
})();
