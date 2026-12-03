/* app_v2.js — WebNet v2 Frontend
   100% real-time neural network visualizer driven strictly by PyTorch telemetry.
   Zero simulated waves or Math.random() — every node, edge, gradient, attention head,
   parameter delta, prediction, and phase matches live server tensor execution.
*/
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);

  const SRC_COLORS = {
    arxiv:         '#3b82f6',
    wikipedia:     '#4cc38a',
    openalex:      '#06b6d4',
    stackexchange: '#f97316',
    europepmc:     '#a78bfa',
    github:        '#e5484d',
    gutenberg:     '#f59e0b',
    news:          '#64748b',
    'user-url':    '#ec4899',
    'grok-teacher':'#f43f5e',
    local:         '#22c55e',
    web:           '#94a3b8',
  };

  const CAT_COLORS = {
    lower: '#4cc38a',
    upper: '#3b82f6',
    digit: '#06b6d4',
    punct: '#f59e0b',
    space: '#a78bfa',
    ctrl:  '#64748b',
  };

  const state = {
    tel: null,
    visMode: 'graph',       // graph | attention | lens | layers | embed
    attnBlock: 'block1',    // block1 .. block10
    chartMode: 'loss',      // loss | grad
    lastStep: -1,
    lastSeq: -1,
    stepAnimStart: 0,
    stepAnimDur: 240,
    hitNodes: [],
    hitAttnCells: [],
    hitLensRows: [],
    hitEmbedPts: [],
    hoveredNode: null,      // { colIdx, nodeIdx }
    pinnedNode: null,       // { colIdx, nodeIdx, label }
    chartPoints: [],
    chartHoverX: null,
    lastAutoPredictStep: -1,
    lastAutoPredictAt: -9999,
    predictInFlight: false,
  };

  // ── Formatting & Canvas Helpers ────────────────────────────────────────────
  function fmtNum(n) {
    return Number(n || 0).toLocaleString('en-US');
  }

  function fmtChars(n) {
    const v = Number(n || 0);
    if (v >= 1e6) return (v / 1e6).toFixed(2) + 'M chars';
    if (v >= 1e3) return (v / 1e3).toFixed(1) + 'K chars';
    return `${v} chars`;
  }

  function escHtml(s) {
    return String(s ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function fmtToken(ch, compact = false) {
    if (!ch) return '';
    if (ch === 'space') return compact ? 'spc' : '·';
    if (ch === '\\n') return compact ? '↵' : '\\n';
    if (ch === '\\t') return compact ? '→' : '\\t';
    return ch;
  }

  function resizeCanvas(canvas, wrap) {
    const rect = wrap.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(20, Math.floor(rect.width));
    const h = Math.max(20, Math.floor(rect.height));
    const pw = Math.floor(w * dpr);
    const ph = Math.floor(h * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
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

  async function apiPost(path, body) {
    const res = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    return res.json();
  }

  // ── Controls Wiring ────────────────────────────────────────────────────────
  $('speedGroup').addEventListener('click', async (e) => {
    const seg = e.target.closest('[data-speed]');
    if (!seg) return;
    const speed = seg.dataset.speed;
    $('speedGroup').querySelectorAll('.seg').forEach((b) => b.classList.toggle('active', b === seg));
    await apiPost('/api/control', { action: 'speed', value: speed });
  });

  $('lrScaleSel')?.addEventListener('change', async (e) => {
    await apiPost('/api/control', { action: 'lr_scale', value: parseFloat(e.target.value) || 1.0 });
  });

  $('saveCkptBtn')?.addEventListener('click', async () => {
    const btn = $('saveCkptBtn');
    const old = btn.textContent;
    btn.textContent = 'Saving…';
    try {
      const res = await apiPost('/api/checkpoint/save', {});
      btn.textContent = res && res.ok ? 'Saved' : 'Wait…';
    } catch (_) {
      btn.textContent = 'Error';
    }
    setTimeout(() => { btn.textContent = old; }, 1200);
  });

  $('sourceDist')?.addEventListener('click', async (e) => {
    const row = e.target.closest('.src-row[data-src]');
    if (!row) return;
    await apiPost('/api/control', { action: 'toggle_source', value: row.dataset.src });
  });

  $('chartModeTab')?.addEventListener('click', (e) => {
    const seg = e.target.closest('[data-cmode]');
    if (!seg) return;
    state.chartMode = seg.dataset.cmode;
    $('chartModeTab').querySelectorAll('.seg').forEach((b) => b.classList.toggle('active', b === seg));
    const leg = $('chartLegend');
    if (leg) {
      leg.innerHTML = state.chartMode === 'grad'
        ? '<span class="leg-item"><i class="sw grad"></i>Grad norm ‖∇‖</span><span class="leg-item"><i class="sw fwd"></i>LR (×10⁻³)</span><span class="leg-item"><i class="sw neg"></i>Clip limit (1.0)</span>'
        : '<span class="leg-item"><i class="sw fwd"></i>EMA loss</span><span class="leg-item"><i class="sw raw"></i>Batch loss</span><span class="leg-item"><i class="sw pos"></i>Accuracy</span><span class="leg-item"><i class="sw val"></i>Val loss</span>';
    }
    drawChart();
  });

  $('promptPresets')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-prompt]');
    if (!btn) return;
    $('promptInput').value = btn.dataset.prompt || 'The ';
    runPredict(false);
  });

  $('toggleBtn').addEventListener('click', async () => {
    const nextRun = state.tel ? !state.tel.running : true;
    await apiPost('/api/control', { action: 'toggle_run', value: nextRun });
  });

  $('stepBtn').addEventListener('click', async () => {
    await apiPost('/api/control', { action: 'step' });
  });

  $('resetBtn').addEventListener('click', async () => {
    if (!confirm('Reset model weights, training progress, and ingested corpus?')) return;
    const res = await apiPost('/api/control', { action: 'reset' });
    if (res && res.state) applyTelemetry(res.state);
  });

  $('autoCrawlChk').addEventListener('change', async (e) => {
    await apiPost('/api/control', { action: 'auto_crawl', value: e.target.checked });
  });

  $('fetchNowBtn').addEventListener('click', async () => {
    $('crawlerStatusLine').textContent = 'Fetching curated internet document…';
    await apiPost('/api/control', { action: 'fetch_now' });
  });

  $('crawlForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const inp = $('crawlInput');
    const q = inp.value.trim();
    if (!q) return;
    $('crawlerStatusLine').textContent = `Queued: ${q}`;
    await apiPost('/api/crawl', { query: q });
    inp.value = '';
  });

  $('visTab').addEventListener('click', (e) => {
    const seg = e.target.closest('[data-vis]');
    if (!seg) return;
    state.visMode = seg.dataset.vis;
    $('visTab').querySelectorAll('.seg').forEach((b) => b.classList.toggle('active', b === seg));
    $('attnTab').classList.toggle('hidden', state.visMode !== 'attention');
    $('netLegend').classList.toggle('hidden', state.visMode !== 'graph');
    hideTip($('netTip'));
  });

  $('attnTab').addEventListener('click', (e) => {
    const seg = e.target.closest('[data-blk]');
    if (!seg) return;
    state.attnBlock = seg.dataset.blk;
    $('attnTab').querySelectorAll('.seg').forEach((b) => b.classList.toggle('active', b === seg));
  });

  function setNetExpanded(on) {
    const panel = $('netPanel');
    const btn = $('expandNetBtn');
    if (!panel || !btn) return;
    panel.classList.toggle('expanded', on);
    btn.textContent = on ? 'Collapse' : 'Expand';
    document.body.style.overflow = on ? 'hidden' : '';
    if (state.tel) drawNetworkScene(performance.now());
  }

  $('expandNetBtn')?.addEventListener('click', () => {
    setNetExpanded(!$('netPanel').classList.contains('expanded'));
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && $('netPanel')?.classList.contains('expanded')) {
      setNetExpanded(false);
    }
  });

  $('promptForm').addEventListener('submit', (e) => {
    e.preventDefault();
    runPredict();
  });

  async function runPredict(auto = false) {
    if (state.predictInFlight) return;
    const prompt = $('promptInput').value || 'The ';
    const temp = parseFloat($('tempInput')?.value) || 0.82;
    const topP = parseFloat($('topPInput')?.value) || 0.92;
    const topK = parseInt($('topKInput')?.value ?? '50', 10);
    const rep = parseFloat($('repInput')?.value) || 1.18;
    const greedy = Boolean($('greedyChk')?.checked);
    state.predictInFlight = true;
    try {
      const res = await apiPost('/api/predict', {
        prompt,
        temperature: temp,
        top_p: topP,
        top_k: Number.isFinite(topK) ? topK : 50,
        rep_penalty: rep,
        greedy,
        max_new_tokens: auto ? 96 : 140,
      });
      renderPromptLab(res);
    } catch (_) {
      // ignore transient network errors
    } finally {
      state.predictInFlight = false;
    }
  }

  function renderPromptLab(res) {
    if (!res) return;
    const trace = res.trace || [];
    if (trace.length) {
      const spans = trace.map((t) => {
        const p = Number(t.prob || 0);
        let bg = 'transparent';
        if (p >= 0.65) bg = 'rgba(76, 195, 138, 0.22)';
        else if (p >= 0.30) bg = 'rgba(59, 130, 246, 0.16)';
        else if (p < 0.10) bg = 'rgba(245, 158, 11, 0.16)';
        const tip = `Char '${t.disp}' · P=${(p * 100).toFixed(1)}% · H=${Number(t.entropy || 0).toFixed(2)}b · Greedy='${t.greedy}'`;
        return `<span class="tok-span" style="background:${bg}" title="${escHtml(tip)}">${escHtml(t.char)}</span>`;
      }).join('');
      $('genOut').innerHTML = `<span class="gen-prompt">${escHtml(res.prompt)}</span><span class="gen-cont">${spans}</span>`;
      if ($('genStatsMeta')) {
        $('genStatsMeta').textContent = `Mean P: ${Number(res.mean_prob || 0).toFixed(1)}% · Mean H: ${Number(res.mean_entropy || 0).toFixed(2)} bits · EMA step ${fmtNum(res.step || 0)}`;
      }
    } else {
      $('genOut').innerHTML =
        `<span class="gen-prompt">${escHtml(res.prompt)}</span>` +
        `<span class="gen-cont">${escHtml(res.completion)}</span>`;
    }

    const bars = res.top_next || [];
    $('nextBars').innerHTML = bars.slice(0, 5).map((item) => {
      const pct = (item.prob * 100).toFixed(1);
      return `
        <div class="pred-row">
          <span class="pred-char">${escHtml(fmtToken(item.char, true))}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, item.prob * 100)}%"></div></div>
          <span class="pred-pct">${pct}%</span>
        </div>`;
    }).join('');
  }

  // ── Telemetry Handler ──────────────────────────────────────────────────────
  function applyTelemetry(tel) {
    if (!tel) return;
    state.tel = tel;

    if (tel.seq !== state.lastSeq || tel.step !== state.lastStep) {
      state.lastSeq = tel.seq;
      state.lastStep = tel.step;
      state.stepAnimStart = performance.now();
      state.stepAnimDur = tel.step_ms
        ? Math.max(180, Math.min(2600, tel.step_ms * 0.92))
        : 240;
    }

    // Header & status dot
    const dot = $('statusDot');
    const stxt = $('statusText');
    if (!tel.active_doc) {
      dot.className = 'dot connecting';
      stxt.textContent = 'Seeding corpus…';
    } else if (tel.running) {
      dot.className = 'dot live';
      stxt.textContent = `Training · ${Number(tel.step_ms || 0).toFixed(1)} ms/step`;
    } else {
      dot.className = 'dot paused';
      stxt.textContent = tel.phase && tel.phase !== 'idle' && tel.phase !== 'live'
        ? `Paused (${tel.phase})`
        : 'Paused';
    }

    $('toggleLbl').textContent = tel.running ? 'Pause' : 'Resume';
    $('runIcon').innerHTML = tel.running
      ? '<rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/>'
      : '<polygon points="6 4 20 12 6 20 6 4"/>';

    $('speedGroup').querySelectorAll('.seg').forEach((b) => {
      b.classList.toggle('active', b.dataset.speed === tel.speed_mode);
    });

    if (tel.arch) $('archPill').textContent = tel.arch;
    const nHiddenLayers = (tel.node_order || []).length || ((tel.num_blocks || 10) * 2 + 1);
    if (tel.param_count) {
      $('paramsMeta').textContent = `${fmtNum(tel.param_count)} params · ${nHiddenLayers} neural layers`;
    }

    // Sync Attention tabs to live number of Transformer blocks
    const nBlocks = tel.num_blocks || 10;
    const attnTab = $('attnTab');
    if (attnTab && attnTab.children.length !== nBlocks) {
      attnTab.innerHTML = Array.from({ length: nBlocks }, (_, i) => {
        const blk = `block${i + 1}`;
        const active = state.attnBlock === blk ? ' active' : '';
        return `<button class="seg${active}" data-blk="${blk}">B${i + 1}</button>`;
      }).join('');
    }

    // LR bar (200-step warm-up -> 2.5e-3 peak * lr_scale)
    const lr = Number(tel.lr || 0);
    const lrScale = Number(tel.lr_scale || 1.0);
    const lrPct = Math.min(100, Math.max(2, (lr / (2.5e-3 * Math.max(0.25, lrScale))) * 100));
    $('lrVal').textContent = lr.toExponential(1);
    if ($('lrScaleSel') && Math.abs(parseFloat($('lrScaleSel').value) - lrScale) > 0.05) {
      $('lrScaleSel').value = String(lrScale);
    }
    $('lrFill').style.width = `${lrPct.toFixed(1)}%`;
    $('lrScheduleVal').textContent = (tel.step || 0) <= 200
      ? `warm-up (${tel.step || 0}/200)`
      : `cosine decay (${lrScale}×) · ${lr.toExponential(1)}`;
    const ck = tel.checkpoint || {};
    if ($('ckptMeta')) {
      $('ckptMeta').textContent = ck.last_saved_step
        ? `ckpt step ${fmtNum(ck.last_saved_step)}${ck.best_val_loss != null ? ` · best val ${Number(ck.best_val_loss).toFixed(3)}` : ''}`
        : 'ckpt: pending';
    }

    // Phase timing readout in legend
    const pms = tel.phase_ms || {};
    if (pms.forward || pms.backward) {
      $('phaseMsMeta').textContent =
        `Fwd ${Number(pms.forward || 0).toFixed(1)}ms · ` +
        `Loss ${Number(pms.loss || 0).toFixed(1)}ms · ` +
        `Bwd ${Number(pms.backward || 0).toFixed(1)}ms · ` +
        `Upd ${Number(pms.update || 0).toFixed(1)}ms`;
    }

    // Top 6 stats cards
    const emaLoss = Number(tel.ema_loss ?? 4.585);
    const initLoss = Number(tel.initial_loss ?? 4.585);
    const lossDelta = emaLoss - initLoss;
    const bpc = Number(tel.bpc ?? (emaLoss / Math.LN2));
    $('sLoss').textContent = emaLoss.toFixed(3);
    const lossSub = $('sLossSub');
    lossSub.textContent = (tel.step || 0) > 0
      ? `${lossDelta <= 0 ? '' : '+'}${lossDelta.toFixed(2)} · ${bpc.toFixed(2)} bpc`
      : 'baseline 4.585';
    lossSub.classList.toggle('good', lossDelta < -0.15);

    const vm = tel.val_metrics || {};
    if (tel.val_loss != null) {
      $('sValLoss').textContent = Number(tel.val_loss).toFixed(3);
      const bestStr = tel.best_val_loss != null ? `best ${Number(tel.best_val_loss).toFixed(3)}` : 'EMA holdout';
      $('sValSub').textContent = vm.val_docs ? `${bestStr} · ${vm.val_docs} docs` : bestStr;
    } else {
      $('sValLoss').textContent = '--';
      $('sValSub').textContent = (tel.step || 0) < 15 ? 'starts at step 15' : 'awaiting holdout';
    }

    const ppl = Number(tel.perplexity ?? Math.exp(Math.min(emaLoss, 10)));
    $('sPpl').textContent = ppl > 999 ? '>999' : ppl.toFixed(1);
    $('sPplSub').textContent = tel.max_logit
      ? `max|z| ${Number(tel.max_logit).toFixed(1)} · zL ${Number(tel.z_loss || 0).toFixed(4)}`
      : '98-token vocab';

    const emaAcc = Number(tel.ema_acc ?? 0);
    const batchAcc = Number(tel.acc ?? 0);
    $('sAcc').textContent = `${emaAcc.toFixed(1)}%`;
    $('sAccSub').textContent = `batch ${batchAcc.toFixed(1)}%`;

    if ($('sGrad')) {
      const gnRaw = Number(tel.grad_norm_raw || 0);
      const gnEma = Number(tel.ema_grad_norm || gnRaw);
      const clipPct = Number(tel.clip_rate || 0);
      $('sGrad').textContent = (tel.step || 0) > 0 ? gnRaw.toFixed(2) : '--';
      const gradSub = $('sGradSub');
      gradSub.textContent = `ema ${gnEma.toFixed(2)} · clip ${clipPct.toFixed(0)}%`;
      gradSub.classList.toggle('warn', gnRaw > 1.0);
    }

    $('sStep').textContent = fmtNum(tel.step || 0);
    const tokRate = Number(tel.tok_per_sec || 0);
    $('sStepSub').textContent = tokRate > 0
      ? `${fmtNum(tokRate)} tok/s · ${fmtNum(tel.tokens_seen || 0)} tok`
      : `${fmtNum(tel.tokens_seen || 0)} tokens`;

    // Left rail: Crawler, Hygiene, Sources & Active Training Text
    const cr = tel.crawler || {};
    $('crawlMeta').textContent = `${cr.total_pages || 0} pages`;
    $('totalCharsSm').textContent = fmtChars(cr.total_chars || 0);
    $('autoCrawlChk').checked = Boolean(cr.auto_crawl);

    if ($('hygieneMeta')) {
      $('hygieneMeta').innerHTML =
        `<span class="mono-sm">Corpus: ${cr.active_docs || (cr.docs || []).length}/240</span>` +
        `<span class="mono-sm">Filtered: ${cr.rejected_quality || 0} qual · ${cr.rejected_dup || 0} dup</span>`;
    }

    if ($('robotsMeta')) {
      const rs = cr.robots_stats || {};
      const pausedCnt = Array.isArray(rs.paused_domains) ? rs.paused_domains.length : 0;
      const pauseTag = pausedCnt > 0 ? ` · ${pausedCnt} paused` : '';
      $('robotsMeta').innerHTML =
        `<span class="mono-sm">robots.txt: ${rs.robots_allowed || 0} ok · ${rs.robots_blocked || 0} skip · ${rs.sitemaps_parsed || 0} map</span>` +
        `<span class="mono-sm">${rs.domain_delay_sec || 12}s/dom · d≤${rs.max_depth ?? 2} · ${rs.pages_in_run || 0}/${rs.max_pages_per_run || 1000}${pauseTag}</span>`;
    }

    if ($('selfCrawlerSummary')) {
      const rs = cr.robots_stats || {};
      const ev0Txt = cr.events && cr.events[0] ? `${cr.events[0].status}: ${cr.events[0].detail}` : (cr.status || 'Crawling');
      $('selfCrawlerSummary').textContent =
        `Pages: ${fmtNum(cr.total_pages || 0)} · robots.txt ok=${rs.robots_allowed || 0}, skip=${rs.robots_blocked || 0}, sitemaps=${rs.sitemaps_parsed || 0}, frontier=${rs.frontier_size || 0} · ${ev0Txt}`;
    }

    if ($('selfDomainBoosts') && tel.domain_boosts) {
      const entries = Object.entries(tel.domain_boosts);
      $('selfDomainBoosts').innerHTML = entries.map(([dom, mul]) =>
        `<span class="chip-btn" style="cursor:default">${escHtml(dom)}: <strong style="color:${Number(mul) > 1.2 ? 'var(--acc)' : 'var(--pos)'}">${Number(mul).toFixed(2)}×</strong></span>`
      ).join('');
    }

    const ev0 = cr.events && cr.events[0];
    $('crawlerStatusLine').textContent = ev0
      ? `${ev0.status}: ${ev0.detail}`
      : (cr.status || 'Curated crawler ready');

    // Interactive Source distribution horizontal bars (click to toggle source on/off)
    const counts = cr.source_counts || {};
    const enabledSet = new Set(cr.enabled_sources && cr.enabled_sources.length ? cr.enabled_sources : Object.keys(counts));
    const healthMap = cr.source_health || {};
    const totalSrc = Math.max(1, Object.values(counts).reduce((a, b) => a + b, 0));
    const srcEntries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
    $('sourceDist').innerHTML = srcEntries.map(([src, cnt]) => {
      const pct = (cnt / totalSrc * 100).toFixed(1);
      const col = SRC_COLORS[src] || '#64748b';
      const isOn = enabledSet.has(src);
      const sh = healthMap[src] || {};
      const hCls = !isOn ? 'off' : ((sh.streak_err || 0) > 0 ? 'warn' : '');
      return `
        <div class="src-row ${isOn ? '' : 'disabled'}" data-src="${escHtml(src)}" title="Click to ${isOn ? 'pause' : 'enable'} ${escHtml(src)} crawl">
          <span class="src-name"><i class="src-hdot ${hCls}"></i>${escHtml(src)}</span>
          <div class="src-track"><div class="src-fill" style="width:${pct}%;background:${col}"></div></div>
          <span class="src-count">${cnt}</span>
        </div>`;
    }).join('');

    // Active training text card + quality breakdown chips
    if (tel.active_doc) {
      const ad = tel.active_doc;
      $('activeDocSource').textContent = ad.source || ad.domain || '--';
      $('activeDocSource').style.color = SRC_COLORS[ad.source] || 'var(--acc)';
      const link = $('activeDocLink');
      link.textContent = ad.title || ad.url || 'Untitled';
      link.href = ad.url || '#';
      const ctxWin = tel.context_window || '';
      $('ctxBefore').textContent = ctxWin.slice(-240);
      $('ctxBefore').parentElement.title = `Context window (${ctxWin.length} chars):\n${ctxWin}`;
      $('ctxTarget').textContent = tel.target_char ? fmtToken(tel.target_char, true) : '';
      const q = Number(ad.quality || 0);
      $('qualityFill').style.width = `${Math.min(100, q * 100).toFixed(0)}%`;
      $('qualityPct').textContent = `${(q * 100).toFixed(0)}%`;
      const qd = ad.q_detail || {};
      if ($('qualityDetailMeta')) {
        const chips = [];
        if (qd.alpha_ratio != null) chips.push(`<span class="q-chip">alpha ${(qd.alpha_ratio * 100).toFixed(0)}%</span>`);
        if (qd.en_ratio != null) chips.push(`<span class="q-chip">en ${(qd.en_ratio * 100).toFixed(0)}%</span>`);
        if (qd.richness != null) chips.push(`<span class="q-chip">lex ${(qd.richness * 100).toFixed(0)}%</span>`);
        if (ad.has_val) chips.push(`<span class="q-chip">held-out val</span>`);
        $('qualityDetailMeta').innerHTML = chips.join('');
      }
    }

    // Live crawl event feed
    const evs = (cr.events || []).slice(0, 8);
    if ($('eventList') && evs.length) {
      $('eventList').innerHTML = evs.map((ev) => `
        <div class="event-item ${ev.ok === false ? 'err' : ''}" title="${escHtml(ev.detail || '')}">
          <span class="event-st">${escHtml(ev.status || '')}</span>
          <span class="event-dt">${escHtml(ev.detail || '')}</span>
        </div>`).join('');
    }

    // Held-out domain benchmark table
    if ($('domainBenchBody')) {
      const doms = (vm.domains || []);
      if (doms.length) {
        if ($('valPoolMeta')) {
          $('valPoolMeta').textContent = `EMA weights · ${vm.val_docs || 0} held-out tails · acc ${Number(vm.val_acc || 0).toFixed(1)}%`;
        }
        $('domainBenchBody').innerHTML =
          `<div class="bench-head"><span>Domain</span><span style="text-align:right">Docs</span><span style="text-align:right">Loss</span><span style="text-align:right">BPC</span><span style="text-align:right">PPL</span><span style="text-align:right">Acc</span></div>` +
          doms.map((d) => `
            <div class="bench-row">
              <span class="bench-dom">${escHtml(d.domain)}</span>
              <span class="bench-num">${d.docs || 0}</span>
              <span class="bench-num">${d.loss != null ? Number(d.loss).toFixed(3) : '--'}</span>
              <span class="bench-num">${d.bpc != null ? Number(d.bpc).toFixed(2) : '--'}</span>
              <span class="bench-num">${d.ppl != null ? Number(d.ppl).toFixed(1) : '--'}</span>
              <span class="bench-acc">${d.acc != null ? `${Number(d.acc).toFixed(1)}%` : '--'}</span>
            </div>`).join('');
      }
    }

    // Fixed benchmark + regression alert banner
    const fb = tel.fixed_benchmark || null;
    const ra = tel.regression_alert || (fb && fb.regression) || null;
    if ($('benchAlertBanner') && ra) {
      const sev = ra.active ? (ra.severity === 'critical' ? 'critical' : 'warn') : 'ok';
      $('benchAlertBanner').className = `alert-banner ${sev}`;
      $('benchAlertBanner').textContent = ra.message || (ra.active ? 'Benchmark regression detected' : 'Fixed benchmark healthy');
    }
    if ($('fixedBenchBody') && fb && Array.isArray(fb.domains) && fb.domains.length) {
      if ($('fixedBenchMeta')) {
        $('fixedBenchMeta').textContent =
          `step ${fmtNum(fb.step || 0)} · loss ${Number(fb.bench_loss || 0).toFixed(3)} · ${Number(fb.bench_bpb || 0).toFixed(2)} bpb · best ${Number(fb.best_loss || fb.bench_loss || 0).toFixed(3)}`;
      }
      $('fixedBenchBody').innerHTML =
        `<div class="bench-head"><span>Domain</span><span style="text-align:right">Docs</span><span style="text-align:right">Loss</span><span style="text-align:right">BPB</span><span style="text-align:right">Δ Best</span><span style="text-align:right">Acc</span></div>` +
        fb.domains.map((d) => {
          const dlt = Number(d.delta_vs_best || 0);
          const dTxt = dlt > 0 ? `+${dlt.toFixed(3)}` : dlt.toFixed(3);
          const dCol = dlt > 0.08 ? 'var(--neg)' : (dlt <= 0 ? 'var(--pos)' : 'var(--t2)');
          return `
            <div class="bench-row">
              <span class="bench-dom">${escHtml(d.domain)}</span>
              <span class="bench-num">${d.docs || 0}</span>
              <span class="bench-num">${Number(d.loss || 0).toFixed(3)}</span>
              <span class="bench-num">${Number(d.bpb || 0).toFixed(2)}</span>
              <span class="bench-num" style="color:${dCol}">${dTxt}</span>
              <span class="bench-acc">${Number(d.acc || 0).toFixed(1)}%</span>
            </div>`;
        }).join('');
    }

    // Ingested pages list
    const docs = (cr.docs || []).slice(0, 10);
    $('docList').innerHTML = docs.map((d) => {
      const col = SRC_COLORS[d.source] || '#64748b';
      return `
        <a class="doc-item" href="${escHtml(d.url || '#')}" target="_blank" rel="noopener">
          <span class="doc-src" style="background:${col}">${escHtml(d.source || '?')}</span>
          <span class="doc-title">${escHtml(d.title || d.domain || '—')}</span>
          <span class="doc-chars">${fmtChars(d.chars || 0)}</span>
        </a>`;
    }).join('');

    // Right rail: Live Predictions
    $('predTargetMeta').textContent = tel.target_char
      ? `Target: ${fmtToken(tel.target_char, false)}`
      : 'Target: --';

    const preds = tel.top_preds || [];
    if (preds.length) {
      $('predList').innerHTML = preds.slice(0, 8).map((p) => {
        const pct = (p.prob * 100).toFixed(1);
        return `
          <div class="pred-row">
            <span class="pred-char ${p.is_target ? 'tgt' : ''}">${escHtml(fmtToken(p.char, true))}</span>
            <div class="bar-track"><div class="bar-fill ${p.is_target ? 'tgt' : ''}" style="width:${Math.min(100, p.prob * 100)}%"></div></div>
            <span class="pred-pct">${pct}%</span>
          </div>`;
      }).join('');
    }

    // Step-by-step Snapshots (EMA weight generations captured at milestone steps)
    const snaps = (tel.snapshots || []).slice(0, 7);
    if (snaps.length) {
      $('snapList').innerHTML = snaps.map((s) => `
        <div class="snap-item">
          <div class="snap-head">
            <span>Step ${fmtNum(s.step)} · loss ${Number(s.loss).toFixed(3)}</span>
            <span class="snap-src">${escHtml(s.source || s.topic || '')}</span>
          </div>
          <div class="snap-out"><span class="gen-prompt">${escHtml(s.prompt)}</span>${escHtml(s.output)}</div>
        </div>`).join('');
    }

    // Periodic Prompt Lab refresh (first load immediately, then every 8s)
    const now = performance.now();
    if (
      $('autoTestChk').checked &&
      (tel.step || 0) > 0 &&
      tel.step !== state.lastAutoPredictStep &&
      (state.lastAutoPredictStep === -1 || now - state.lastAutoPredictAt > 8000)
    ) {
      state.lastAutoPredictStep = tel.step;
      state.lastAutoPredictAt = now;
      runPredict(true);
    }

    drawChart();
    drawSourceDonut(tel);
    if (typeof syncToolsState === 'function') syncToolsState(tel);
  }

  // ── Phase Rail & Real Signal Phase Resolver ────────────────────────────────
  function resolveActivePhase(tel, now, maxCol) {
    if (!tel || !tel.nodes || !tel.nodes.emb) {
      setPhaseRail('');
      return { phase: '', fwdFrontier: -1, bwdFrontier: -1 };
    }

    // Exact PyTorch sub-step phase pushed by backend (in Step or Slow modes!)
    const serverPhase = tel.phase || 'live';
    if (serverPhase === 'forward' || serverPhase === 'loss' || serverPhase === 'backward' || serverPhase === 'update') {
      setPhaseRail(serverPhase);
      const frac = Math.min(1, Math.max(0, (now - state.stepAnimStart) / 220));
      if (serverPhase === 'forward') return { phase: 'forward', fwdFrontier: 0.5 + frac * (maxCol - 0.5), bwdFrontier: -1 };
      if (serverPhase === 'loss') return { phase: 'loss', fwdFrontier: maxCol, bwdFrontier: -1 };
      if (serverPhase === 'backward') return { phase: 'backward', fwdFrontier: -1, bwdFrontier: maxCol - frac * (maxCol - 1.0) };
      return { phase: 'update', fwdFrontier: -1, bwdFrontier: -1 };
    }

    // When paused in live mode, show static real snapshot without fake motion
    if (!tel.running) {
      setPhaseRail('');
      return { phase: 'paused', fwdFrontier: -1, bwdFrontier: -1 };
    }

    // Live/Max mode: sweep actual step's forward -> loss -> backward -> update across normalized durations
    const p = Math.min(1, Math.max(0, (now - state.stepAnimStart) / Math.max(1, state.stepAnimDur)));
    const pms = tel.phase_ms || {};
    const totalMs = (pms.forward || 0) + (pms.loss || 0) + (pms.backward || 0) + (pms.update || 0);
    const fw = Math.max(0.22, totalMs > 0 ? (pms.forward || 0) / totalMs : 0.32);
    const lw = Math.max(0.08, totalMs > 0 ? (pms.loss || 0) / totalMs : 0.10);
    const bw = Math.max(0.28, totalMs > 0 ? (pms.backward || 0) / totalMs : 0.38);
    const uw = Math.max(0.18, totalMs > 0 ? (pms.update || 0) / totalMs : 0.20);
    const wSum = fw + lw + bw + uw;
    const fEnd = fw / wSum;
    const lEnd = (fw + lw) / wSum;
    const bEnd = (fw + lw + bw) / wSum;

    let phase = 'update';
    let fwdFrontier = -1;
    let bwdFrontier = -1;
    if (p < fEnd) {
      phase = 'forward';
      fwdFrontier = (p / fEnd) * maxCol;
    } else if (p < lEnd) {
      phase = 'loss';
    } else if (p < bEnd) {
      phase = 'backward';
      bwdFrontier = maxCol - ((p - lEnd) / (bEnd - lEnd)) * (maxCol - 1.0);
    }
    setPhaseRail(phase);
    return { phase, fwdFrontier, bwdFrontier };
  }

  function setPhaseRail(phase) {
    const map = { forward: 'on-f', loss: 'on-l', backward: 'on-b', update: 'on-u' };
    document.querySelectorAll('.ph').forEach((el) => {
      el.classList.remove('on-f', 'on-l', 'on-b', 'on-u');
      const cls = map[phase];
      if (cls && el.dataset.ph === phase) el.classList.add(cls);
    });
  }

  // ── Canvas 1: Live 9-Column Neural Network Graph ───────────────────────────
  function drawNetworkScene(now) {
    const { ctx, w, h } = resizeCanvas($('netCanvas'), $('netWrap'));
    ctx.clearRect(0, 0, w, h);

    const tel = state.tel;
    if (!tel || !tel.nodes || !tel.nodes.emb) {
      ctx.fillStyle = '#7a8296';
      ctx.font = '13px "Inter", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Crawling curated internet sources to start PyTorch training…', w / 2, h / 2);
      setPhaseRail('');
      return;
    }

    const nHidden = (tel.node_order || []).length || ((tel.num_blocks || 10) * 2 + 1);
    const { phase, fwdFrontier, bwdFrontier } = resolveActivePhase(tel, now, nHidden + 1);

    if (state.visMode === 'attention') {
      drawAttentionView(ctx, w, h, tel);
      return;
    }
    if (state.visMode === 'lens') {
      drawLogitLensView(ctx, w, h, tel);
      return;
    }
    if (state.visMode === 'layers') {
      drawLayerStatsView(ctx, w, h, tel);
      return;
    }
    if (state.visMode === 'embed') {
      drawEmbeddingPcaView(ctx, w, h, tel);
      return;
    }

    drawGraphView(ctx, w, h, tel, phase, fwdFrontier, bwdFrontier);
  }

  function drawArrowhead(ctx, x1, y1, x2, y2, size, color) {
    const ang = Math.atan2(y2 - y1, x2 - x1);
    const cos = Math.cos(ang);
    const sin = Math.sin(ang);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - size * cos + size * 0.45 * sin, y2 - size * sin - size * 0.45 * cos);
    ctx.lineTo(x2 - size * cos - size * 0.45 * sin, y2 - size * sin + size * 0.45 * cos);
    ctx.closePath();
    ctx.fill();
  }

  function circleEndpoint(cx, cy, tx, ty, inset) {
    const dx = tx - cx;
    const dy = ty - cy;
    const dist = Math.hypot(dx, dy) || 1;
    return { x: cx + (dx / dist) * inset, y: cy + (dy / dist) * inset };
  }

  function drawGraphView(ctx, w, h, tel, phase, fwdFrontier, bwdFrontier) {
    const nodeOrder = (tel.node_order && tel.node_order.length)
      ? tel.node_order
      : Object.keys(tel.nodes || {});
    const nBlocks = tel.num_blocks || Math.max(1, Math.floor((nodeOrder.length - 1) / 2));
    const visStride = tel.vis_stride || 6;

    const padTop = 50;
    const padBot = 48;
    const usableH = h - padTop - padBot;

    const layers = [
      { key: 'input', title: 'Context', medTitle: 'Ctx', shortTitle: 'In', count: Math.min(8, (tel.input_tail || []).length) || 8 },
    ];
    nodeOrder.forEach((nk) => {
      if (nk === 'emb') {
        layers.push({ key: 'emb', title: 'Embed', medTitle: 'Emb', shortTitle: 'E', count: 16, statName: 'Tok Emb' });
      } else if (nk.startsWith('attn')) {
        const idx = nk.slice(4);
        layers.push({ key: nk, title: `Attn ${idx}`, medTitle: `Attn${idx}`, shortTitle: `A${idx}`, count: 16, statName: `Attn ${idx}` });
      } else if (nk.startsWith('mlp')) {
        const idx = nk.slice(3);
        layers.push({ key: nk, title: `SwiGLU ${idx}`, medTitle: `MLP${idx}`, shortTitle: `M${idx}`, count: 16, statName: `SwiGLU ${idx}` });
      }
    });
    const outColIdx = layers.length;
    layers.push({
      key: 'output',
      title: 'Next char',
      medTitle: 'Next',
      shortTitle: 'Out',
      count: Math.min(8, (tel.top_preds || []).length) || 8,
    });

    const roughStep = (w - 110) / Math.max(1, layers.length - 1);
    const compact = roughStep < 38;
    const medCompact = roughStep < 68;
    const outHalfW = compact ? 25 : 31;
    const padL = compact ? 42 : 48;
    const padR = compact ? 74 : 94;
    const usableW = w - padL - padR;
    const colStep = usableW / Math.max(1, layers.length - 1);
    const nodeR = Math.max(4.4, Math.min(11.0, Math.min(colStep * 0.25, usableH / 40)));

    const colXs = layers.map((_, idx) => padL + colStep * idx);
    const positions = [];
    const hitNodes = [];

    layers.forEach((layer, colIdx) => {
      const pts = [];
      const n = layer.count;
      const spanH = n <= 8 ? usableH * 0.78 : usableH;
      const startY = padTop + (usableH - spanH) / 2;
      for (let i = 0; i < n; i++) {
        const y = n === 1 ? padTop + usableH / 2 : startY + (spanH * i) / (n - 1);
        pts.push({ x: colXs[colIdx], y });
      }
      positions.push(pts);
    });

    const statMap = {};
    (tel.layer_stats || []).forEach((s) => { statMap[s.name] = s; });
    const attnEnt = ((tel.attention || {}).entropy) || {};

    const focus = state.pinnedNode || state.hoveredNode;
    const hasFocus = Boolean(focus);

    // 0. Transformer Block Brackets (dynamic across B1..BN) & Residual Bypass Arcs
    for (let bi = 1; bi <= nBlocks; bi++) {
      const c1 = 2 + (bi - 1) * 2;
      const c2 = c1 + 1;
      if (c2 >= outColIdx) break;
      const inset = Math.min(14, colStep * 0.42);
      const x1 = colXs[c1] - inset;
      const x2 = colXs[c2] + inset;
      ctx.strokeStyle = 'rgba(238, 240, 245, 0.14)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x1, 18);
      ctx.lineTo(x1, 13);
      ctx.lineTo(x2, 13);
      ctx.lineTo(x2, 18);
      ctx.stroke();

      ctx.fillStyle = '#7a8296';
      ctx.font = '8.5px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      const ent = attnEnt[`block${bi}`];
      const title = !compact && ent != null ? `B${bi} · ${ent.toFixed(1)}b` : `B${bi}`;
      ctx.fillText(title, (x1 + x2) / 2, 10);
    }

    const topNodeY = positions[1][0].y - nodeR - 3;
    for (let ci = 1; ci < outColIdx - 1; ci++) {
      const x1 = colXs[ci];
      const x2 = colXs[ci + 1];
      const arcActive = fwdFrontier >= ci - 0.1 && fwdFrontier <= ci + 1.1;
      ctx.strokeStyle = arcActive ? 'rgba(59, 130, 246, 0.58)' : 'rgba(163, 169, 184, 0.16)';
      ctx.lineWidth = arcActive ? 1.1 : 0.85;
      ctx.setLineDash([2.5, 2.5]);
      ctx.beginPath();
      ctx.moveTo(x1, topNodeY);
      ctx.quadraticCurveTo((x1 + x2) / 2, topNodeY - (compact ? 8 : 11), x2, topNodeY);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 0b. Causal Self-Attention Arcs on Input Tokens
    const inPts = positions[0];
    const inputAttn = tel.input_attn || [];
    const inHalfW = compact ? 14 : 18;
    if (inPts.length > 1) {
      const lastIn = inPts[inPts.length - 1];
      for (let i = 0; i < inPts.length - 1; i++) {
        const att = Number(inputAttn[i] || 0);
        const p = inPts[i];
        const pull = 10 + (inPts.length - 1 - i) * 2.8;
        ctx.strokeStyle = `rgba(59, 130, 246, ${Math.min(0.85, 0.14 + att * 4.5)})`;
        ctx.lineWidth = Math.min(1.8, 0.6 + att * 6.5);
        ctx.beginPath();
        ctx.moveTo(p.x - inHalfW, p.y);
        ctx.bezierCurveTo(p.x - inHalfW - pull, p.y, lastIn.x - inHalfW - pull, lastIn.y, lastIn.x - inHalfW - 1, lastIn.y);
        ctx.stroke();
      }
    }

    // 1. Dense Context -> Embed Connections
    const embPts = positions[1];
    const inputEmb = (tel.edges || {}).input_emb || [];
    const inFwdActive = fwdFrontier >= -0.2 && fwdFrontier <= 1.25;

    ctx.beginPath();
    ctx.strokeStyle = hasFocus ? 'rgba(148, 163, 184, 0.04)' : 'rgba(148, 163, 184, 0.22)';
    ctx.lineWidth = 0.6;
    for (let i = 0; i < inPts.length; i++) {
      for (let j = 0; j < embPts.length; j++) {
        ctx.moveTo(inPts[i].x + inHalfW, inPts[i].y);
        ctx.lineTo(embPts[j].x - nodeR - 1, embPts[j].y);
      }
    }
    ctx.stroke();

    for (let i = 0; i < inPts.length && i < inputEmb.length; i++) {
      const att = Number(inputAttn[i] || (1 / Math.max(1, inPts.length)));
      const row = inputEmb[i] || [];
      const xStart = inPts[i].x + inHalfW;
      for (let j = 0; j < embPts.length && j < row.length; j++) {
        const wVal = row[j];
        const sig = Math.abs(wVal) * (0.4 + att * 5.0);
        const incidentFocus = hasFocus && (
          (focus.colIdx === 0 && focus.nodeIdx === i) ||
          (focus.colIdx === 1 && focus.nodeIdx === j)
        );
        if (!incidentFocus && sig < 0.025) continue;

        const dimFactor = hasFocus && !incidentFocus ? 0.14 : 1.0;
        const alpha = (inFwdActive ? Math.min(0.90, 0.22 + sig * 1.5) : Math.min(0.76, 0.16 + sig * 1.2)) * dimFactor;
        const col = inFwdActive
          ? `rgba(59, 130, 246, ${alpha})`
          : (wVal >= 0 ? `rgba(76, 195, 138, ${alpha})` : `rgba(229, 72, 77, ${alpha})`);
        const endPt = circleEndpoint(embPts[j].x, embPts[j].y, xStart, inPts[i].y, nodeR + 1.2);

        ctx.strokeStyle = col;
        ctx.lineWidth = (incidentFocus ? 1.4 : 0.65) + Math.min(1.4, sig * 1.4);
        ctx.beginPath();
        ctx.moveTo(xStart, inPts[i].y);
        ctx.lineTo(endPt.x, endPt.y);
        ctx.stroke();

        if ((incidentFocus || sig > 0.048) && dimFactor > 0.5) {
          drawArrowhead(ctx, xStart, inPts[i].y, endPt.x, endPt.y, 4.0, col);
        }

        if (inFwdActive && sig > 0.065 && dimFactor > 0.5) {
          const t = Math.max(0, Math.min(1, fwdFrontier));
          ctx.fillStyle = '#60a5fa';
          ctx.beginPath();
          ctx.arc(xStart + (endPt.x - xStart) * t, inPts[i].y + (endPt.y - inPts[i].y) * t, 1.8, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // 2. Dynamic Dense Synaptic Mesh + Arrowheads across all 2*L + 1 Hidden/Head Transitions
    const edgeSpecs = [];
    for (let ci = 1; ci < outColIdx - 1; ci++) {
      const srcKey = layers[ci].key;
      const dstKey = layers[ci + 1].key;
      edgeSpecs.push({
        key: `${srcKey}_${dstKey}`,
        c1: ci,
        c2: ci + 1,
        srcKey,
        dstKey,
        scale: dstKey.startsWith('mlp') ? 4.0 : 4.5,
      });
    }
    const lastTapKey = layers[outColIdx - 1].key;
    edgeSpecs.push({
      key: `${lastTapKey}_out`,
      c1: outColIdx - 1,
      c2: outColIdx,
      srcKey: lastTapKey,
      dstKey: null,
      scale: 6.0,
    });

    edgeSpecs.forEach((spec) => {
      const mat = (tel.edges || {})[spec.key];
      if (!mat) return;
      const ptsA = positions[spec.c1];
      const ptsB = positions[spec.c2];
      const srcNode = (tel.nodes || {})[spec.srcKey] || {};
      const srcActs = srcNode.acts || [];
      const srcRms = Math.max(srcNode.rms || 0.05, 0.02);
      const dstGrads = spec.dstKey ? (((tel.nodes || {})[spec.dstKey] || {}).grads || []) : [];

      const fwdActive = fwdFrontier >= spec.c1 - 0.3 && fwdFrontier <= spec.c2 + 0.3;
      const bwdActive = bwdFrontier >= spec.c1 - 0.3 && bwdFrontier <= spec.c2 + 0.3;
      const isOutEdge = spec.c2 === outColIdx;

      // Pass A: Batched structural dense mesh
      ctx.beginPath();
      ctx.strokeStyle = hasFocus ? 'rgba(148, 163, 184, 0.035)' : 'rgba(148, 163, 184, 0.21)';
      ctx.lineWidth = 0.6;
      for (let j = 0; j < mat.length && j < ptsB.length; j++) {
        const row = mat[j];
        for (let i = 0; i < row.length && i < ptsA.length; i++) {
          const sx = ptsA[i].x + nodeR + 0.8;
          const ex = isOutEdge ? ptsB[j].x - outHalfW - 1 : ptsB[j].x - nodeR - 0.8;
          ctx.moveTo(sx, ptsA[i].y);
          ctx.lineTo(ex, ptsB[j].y);
        }
      }
      ctx.stroke();

      // Pass B: Active weighted/current synapses with arrowheads
      for (let j = 0; j < mat.length && j < ptsB.length; j++) {
        const row = mat[j];
        for (let i = 0; i < row.length && i < ptsA.length; i++) {
          const wVal = row[i];
          const absW = Math.abs(wVal);
          const incidentFocus = hasFocus && (
            (focus.colIdx === spec.c1 && focus.nodeIdx === i) ||
            (focus.colIdx === spec.c2 && focus.nodeIdx === j)
          );
          if (!incidentFocus && absW < 0.020) continue;

          const normW = Math.min(1, absW * spec.scale);
          const normSrc = (srcActs[i] || 0) / srcRms;
          const fwdCurrent = Math.min(1, Math.abs(normSrc * wVal) * 3.0);
          const bwdCurrent = spec.dstKey
            ? Math.min(1, Math.abs((dstGrads[j] || 0) * wVal) * 280)
            : (tel.top_preds?.[j]?.is_target ? normW : 0);

          if (!incidentFocus && normW < 0.20 && fwdCurrent < 0.16 && bwdCurrent < 0.14) continue;

          const dimFactor = hasFocus && !incidentFocus ? 0.12 : 1.0;
          let alpha = (0.16 + normW * 0.34 + fwdCurrent * 0.26) * dimFactor;
          let color = wVal >= 0
            ? `rgba(76, 195, 138, ${alpha})`
            : `rgba(229, 72, 77, ${alpha})`;
          let lw = (incidentFocus ? 1.3 : 0.6) + normW * 0.95;

          if (fwdActive && (fwdCurrent > 0.14 || normW > 0.34 || incidentFocus)) {
            color = `rgba(59, 130, 246, ${Math.min(0.92, (alpha + 0.36 + fwdCurrent * 0.22)) * dimFactor})`;
            lw += 0.4;
          } else if (bwdActive && (bwdCurrent > 0.12 || normW > 0.42 || incidentFocus)) {
            color = `rgba(245, 158, 11, ${Math.min(0.92, (alpha + 0.34 + bwdCurrent * 0.22)) * dimFactor})`;
            lw += 0.4;
          }

          const startPt = circleEndpoint(ptsA[i].x, ptsA[i].y, ptsB[j].x, ptsB[j].y, nodeR + 0.8);
          const endPt = isOutEdge
            ? { x: ptsB[j].x - outHalfW - 1, y: ptsB[j].y }
            : circleEndpoint(ptsB[j].x, ptsB[j].y, ptsA[i].x, ptsA[i].y, nodeR + 1.2);

          ctx.strokeStyle = color;
          ctx.lineWidth = lw;
          ctx.beginPath();
          ctx.moveTo(startPt.x, startPt.y);
          ctx.lineTo(endPt.x, endPt.y);
          ctx.stroke();

          if (dimFactor > 0.5 && (incidentFocus || normW > 0.38 || fwdCurrent > 0.28 || bwdCurrent > 0.22)) {
            if (bwdActive && bwdCurrent > 0.20) {
              drawArrowhead(ctx, endPt.x, endPt.y, startPt.x, startPt.y, 3.8, color);
            } else {
              drawArrowhead(ctx, startPt.x, startPt.y, endPt.x, endPt.y, 3.8, color);
            }
          }

          if (dimFactor > 0.5 && fwdActive && fwdCurrent > 0.26 && normW > 0.24) {
            const t = Math.max(0, Math.min(1, fwdFrontier - spec.c1));
            ctx.fillStyle = '#60a5fa';
            ctx.beginPath();
            ctx.arc(startPt.x + (endPt.x - startPt.x) * t, startPt.y + (endPt.y - startPt.y) * t, 1.8, 0, Math.PI * 2);
            ctx.fill();
          } else if (dimFactor > 0.5 && bwdActive && bwdCurrent > 0.20 && normW > 0.24) {
            const t = Math.max(0, Math.min(1, bwdFrontier - spec.c1));
            ctx.fillStyle = '#fbbf24';
            ctx.beginPath();
            ctx.arc(startPt.x + (endPt.x - startPt.x) * t, startPt.y + (endPt.y - startPt.y) * t, 1.8, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    });

    // 3. Neurons, Chips, Outgoing Prediction Arrows & Adaptive Column Footers
    const inputChars = (tel.input_tail || []).slice(-8);
    const topPreds = (tel.top_preds || []).slice(0, 8);

    layers.forEach((layer, colIdx) => {
      const pts = positions[colIdx];
      const cx = colXs[colIdx];

      ctx.fillStyle = phase === 'update' ? '#eef0f5' : '#9aa1b2';
      ctx.font = medCompact ? '500 9px "JetBrains Mono", monospace' : '500 10.5px "Inter", sans-serif';
      ctx.textAlign = 'center';
      const colLabel = compact ? layer.shortTitle : (medCompact ? layer.medTitle : layer.title);
      ctx.fillText(colLabel, cx, 31);

      if (layer.key === 'input') {
        pts.forEach((pt, i) => {
          const ch = inputChars[i] || '';
          const att = Number(inputAttn[i] || 0);
          const isLast = i === pts.length - 1;
          const isFocused = focus && focus.colIdx === 0 && focus.nodeIdx === i;

          ctx.fillStyle = isLast ? '#1a2335' : '#121620';
          ctx.strokeStyle = isFocused
            ? '#06b6d4'
            : isLast
              ? '#3b82f6'
              : `rgba(59, 130, 246, ${Math.min(0.88, 0.25 + att * 2.5)})`;
          ctx.lineWidth = isLast || isFocused ? 1.5 : 1.0;
          roundRect(ctx, pt.x - inHalfW, pt.y - 10, inHalfW * 2, 20, 4);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = '#eef0f5';
          ctx.font = compact ? '9.5px "JetBrains Mono", monospace' : '10.5px "JetBrains Mono", monospace';
          ctx.textBaseline = 'middle';
          ctx.fillText(fmtToken(ch, true), pt.x, pt.y + 0.5);
          ctx.textBaseline = 'alphabetic';

          hitNodes.push({
            colIdx, nodeIdx: i, x: pt.x, y: pt.y, r: 15,
            label: `Token '${fmtToken(ch, false)}'`,
            lines: [
              `Context token [t-${pts.length - 1 - i}]`,
              `Char: '${fmtToken(ch, false)}'`,
              `Blk1 mean attn: ${(att * 100).toFixed(1)}%`,
            ],
          });
        });
        return;
      }

      if (layer.key === 'output') {
        pts.forEach((pt, i) => {
          const pred = topPreds[i];
          if (!pred) return;
          const pct = (pred.prob * 100).toFixed(compact ? 0 : 1);
          const isTgt = pred.is_target;
          const isFocused = focus && focus.colIdx === outColIdx && focus.nodeIdx === i;
          const isLossFlash = phase === 'loss' && isTgt;

          ctx.fillStyle = isTgt
            ? (isLossFlash ? 'rgba(76, 195, 138, 0.30)' : 'rgba(76, 195, 138, 0.16)')
            : '#121620';
          ctx.strokeStyle = isFocused
            ? '#06b6d4'
            : isTgt
              ? '#4cc38a'
              : (i === 0 ? '#3b82f6' : 'rgba(238,240,245,0.28)');
          ctx.lineWidth = isTgt || i === 0 || isFocused ? 1.5 : 1.0;
          roundRect(ctx, pt.x - outHalfW, pt.y - 10, outHalfW * 2, 20, 4);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = isTgt ? '#4cc38a' : '#eef0f5';
          ctx.font = compact ? '9px "JetBrains Mono", monospace' : '10px "JetBrains Mono", monospace';
          ctx.textBaseline = 'middle';
          ctx.fillText(`${fmtToken(pred.char, true)} ${pct}%`, pt.x, pt.y + 0.5);
          ctx.textBaseline = 'alphabetic';

          const maxArr = Math.max(18, padR - outHalfW - 8);
          const arrowLen = Math.max(10, Math.min(maxArr, 10 + pred.prob * (maxArr - 10)));
          const ax1 = pt.x + outHalfW + 1;
          const ax2 = ax1 + arrowLen;
          const aCol = isTgt ? '#4cc38a' : (i === 0 ? '#3b82f6' : 'rgba(163, 169, 184, 0.45)');
          ctx.strokeStyle = aCol;
          ctx.lineWidth = isTgt || i === 0 ? 1.4 : 1.0;
          ctx.beginPath();
          ctx.moveTo(ax1, pt.y);
          ctx.lineTo(ax2 - 2, pt.y);
          ctx.stroke();
          drawArrowhead(ctx, ax1, pt.y, ax2, pt.y, 4.5, aCol);

          hitNodes.push({
            colIdx, nodeIdx: i, x: pt.x, y: pt.y, r: 22,
            label: `Pred '${fmtToken(pred.char, false)}'`,
            lines: [
              `Candidate: '${fmtToken(pred.char, false)}'${isTgt ? ' (Target)' : ''}`,
              `Softmax prob: ${(pred.prob * 100).toFixed(1)}%`,
              pred.logit != null ? `Raw logit: ${pred.logit.toFixed(3)}` : '',
            ].filter(Boolean),
          });
        });

        ctx.fillStyle = phase === 'loss' ? '#4cc38a' : '#7a8296';
        ctx.font = '9px "JetBrains Mono", monospace';
        ctx.fillText(`L=${Number(tel.loss || 0).toFixed(2)}`, cx, h - 10);
        return;
      }

      // Hidden neural units
      const nodeData = (tel.nodes || {})[layer.key] || { acts: [], grads: [], rms: 0.1 };
      const acts = nodeData.acts || [];
      const grads = nodeData.grads || [];
      const layerRms = Math.max(nodeData.rms || 0.08, 0.015);

      const isFwdHit = Math.abs(fwdFrontier - colIdx) < 0.7;
      const isBwdHit = Math.abs(bwdFrontier - colIdx) < 0.7;

      pts.forEach((pt, i) => {
        const act = acts[i] || 0;
        const grad = grads[i] || 0;
        const z = act / layerRms;
        const normMag = Math.abs(Math.tanh(z * 0.85));
        const gMag = Math.min(1, Math.abs(grad) * 35);
        const isFocused = focus && focus.colIdx === colIdx && focus.nodeIdx === i;

        if (isFocused || normMag > 0.68) {
          ctx.fillStyle = isFocused
            ? 'rgba(6, 182, 212, 0.24)'
            : (act >= 0 ? 'rgba(76, 195, 138, 0.15)' : 'rgba(229, 72, 77, 0.15)');
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, nodeR + 2.5, 0, Math.PI * 2);
          ctx.fill();
        }

        ctx.fillStyle = '#0d111a';
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, nodeR, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = act >= 0
          ? `rgba(76, 195, 138, ${0.20 + normMag * 0.74})`
          : `rgba(229, 72, 77, ${0.20 + normMag * 0.74})`;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, Math.max(1.5, nodeR - 1.0), 0, Math.PI * 2);
        ctx.fill();

        ctx.lineWidth = isFocused ? 2.0 : ((isBwdHit || gMag > 0.25) ? 1.6 : 1.15);
        ctx.strokeStyle = isFocused
          ? '#06b6d4'
          : (isBwdHit || gMag > 0.30)
            ? `rgba(245, 158, 11, ${0.50 + gMag * 0.50})`
            : isFwdHit
              ? '#60a5fa'
              : phase === 'update'
                ? '#eef0f5'
                : 'rgba(238, 240, 245, 0.44)';
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, nodeR, 0, Math.PI * 2);
        ctx.stroke();

        hitNodes.push({
          colIdx, nodeIdx: i, x: pt.x, y: pt.y, r: Math.max(7, nodeR + 3),
          label: `${layer.title} · ch[${i * visStride}]`,
          lines: [
            `${layer.title} · ch[${i * visStride}]`,
            `Act: ${act >= 0 ? '+' : ''}${act.toFixed(4)} (${z >= 0 ? '+' : ''}${z.toFixed(2)}σ)`,
            `Grad ∂L/∂a: ${grad >= 0 ? '+' : ''}${grad.toFixed(5)}`,
            `Layer RMS: ${layerRms.toFixed(3)}`,
          ],
        });
      });

      // Layer gradient norm + RMS magnitude beneath column (block-grouped labels when compact so zero overlap!)
      const st = statMap[layer.statName];
      if (st) {
        const gRatio = Math.min(1, st.grad_norm / 1.0);
        const barW = Math.min(40, Math.max(12, colStep * 0.68));
        ctx.fillStyle = 'rgba(238,240,245,0.08)';
        roundRect(ctx, cx - barW / 2, h - 30, barW, 4, 2);
        ctx.fill();

        ctx.fillStyle = phase === 'update' ? '#4cc38a' : '#f59e0b';
        roundRect(ctx, cx - barW / 2, h - 30, Math.max(2, barW * gRatio), 4, 2);
        ctx.fill();

        ctx.font = medCompact ? '8px "JetBrains Mono", monospace' : '9px "JetBrains Mono", monospace';
        if (!medCompact) {
          ctx.fillStyle = '#7a8296';
          ctx.fillText(`∇${st.grad_norm.toFixed(2)}`, cx, h - 17);
          ctx.fillStyle = '#5a6274';
          ctx.fillText(`σ${layerRms.toFixed(2)}`, cx, h - 6);
        } else if (colIdx === 1 || layer.key.startsWith('attn')) {
          const anchorX = colIdx === 1 ? cx : (cx + colStep * 0.5);
          ctx.fillStyle = '#7a8296';
          ctx.fillText(`∇${st.grad_norm.toFixed(2)}`, anchorX, h - 17);
          ctx.fillStyle = '#5a6274';
          ctx.fillText(`σ${layerRms.toFixed(1)}`, anchorX, h - 6);
        }
      }
    });

    if (state.pinnedNode) {
      ctx.fillStyle = 'rgba(6, 182, 212, 0.14)';
      ctx.strokeStyle = 'rgba(6, 182, 212, 0.45)';
      ctx.lineWidth = 1;
      roundRect(ctx, w - 236, h - 24, 228, 18, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#67e8f9';
      ctx.font = '9.5px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`Pinned: ${state.pinnedNode.label} (click blank to clear)`, w - 122, h - 11.5);
    }

    state.hitNodes = hitNodes;
    state.hitAttnCells = [];
    state.hitLensRows = [];
    state.hitEmbedPts = [];
  }

  // ── Canvas 1b: 10-Block Multi-Head Attention Matrix + Head Metrics ─────────
  function drawAttentionView(ctx, w, h, tel) {
    state.hitNodes = [];
    state.hitLensRows = [];
    state.hitEmbedPts = [];
    const attn = tel.attention || {};
    const heads = attn[state.attnBlock];
    const chars = attn.chars || [];

    if (!heads || !chars.length) {
      ctx.fillStyle = '#7a8296';
      ctx.font = '13px "Inter", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Waiting for attention tensor capture…', w / 2, h / 2);
      return;
    }

    const cells = [];
    const nHeads = Math.min(4, heads.length);
    const pad = 16;
    const gap = 16;
    const headW = (w - pad * 2 - gap * (nHeads - 1)) / nHeads;
    const nTok = chars.length;
    const labelPad = 24;
    const gridSide = Math.min(headW - labelPad, h - 72);
    const cellSz = gridSide / nTok;
    const blkLabel = state.attnBlock.replace('block', 'Block ');
    const headMeta = ((attn.head_metrics || {})[state.attnBlock]) || [];

    for (let hd = 0; hd < nHeads; hd++) {
      const gx = pad + hd * (headW + gap) + labelPad;
      const gy = 44;
      const mat = heads[hd];
      const hm = headMeta[hd] || {};

      ctx.fillStyle = '#eef0f5';
      ctx.font = '500 11.5px "Inter", sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(`${blkLabel} · Head ${hd + 1}`, gx, 18);

      if (hm.role) {
        ctx.fillStyle = '#7a8296';
        ctx.font = '9.5px "JetBrains Mono", monospace';
        ctx.fillText(`H=${Number(hm.entropy || 0).toFixed(1)}b · span ${Number(hm.span || 0).toFixed(1)}t · ${hm.role}`, gx, 33);
      }

      for (let q = 0; q < nTok; q++) {
        const qChar = fmtToken(chars[q], true);
        ctx.fillStyle = '#7a8296';
        ctx.font = '9.5px "JetBrains Mono", monospace';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(qChar, gx - 4, gy + q * cellSz + cellSz / 2);

        for (let k = 0; k < nTok; k++) {
          const cx = gx + k * cellSz;
          const cy = gy + q * cellSz;
          if (k > q) {
            ctx.fillStyle = 'rgba(255,255,255,0.015)';
            ctx.fillRect(cx, cy, cellSz - 1, cellSz - 1);
            continue;
          }
          const val = (mat[q] && mat[q][k]) || 0;
          ctx.fillStyle = `rgba(59, 130, 246, ${Math.min(1, 0.06 + Math.pow(val, 0.65) * 1.15)})`;
          ctx.fillRect(cx, cy, cellSz - 1, cellSz - 1);
          cells.push({
            x: cx, y: cy, s: cellSz,
            lines: [
              `${blkLabel} · Head ${hd + 1} (${hm.role || 'attn'})`,
              `Query '${fmtToken(chars[q], false)}' → Key '${fmtToken(chars[k], false)}'`,
              `Attention weight: ${(val * 100).toFixed(1)}%`,
            ],
          });
        }
      }

      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillStyle = '#7a8296';
      for (let k = 0; k < nTok; k++) {
        ctx.fillText(fmtToken(chars[k], true), gx + k * cellSz + cellSz / 2, gy + nTok * cellSz + 4);
      }
      ctx.textBaseline = 'alphabetic';
    }

    state.hitAttnCells = cells;
  }

  // ── Canvas 1c: Mechanistic Logit Lens Across Depth (Emb → B1..B10 → Final) ─
  function drawLogitLensView(ctx, w, h, tel) {
    state.hitNodes = [];
    state.hitAttnCells = [];
    state.hitEmbedPts = [];
    const rows = tel.logit_lens || [];
    if (!rows.length) {
      ctx.fillStyle = '#7a8296';
      ctx.font = '13px "Inter", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Collecting residual-stream Logit Lens projections…', w / 2, h / 2);
      return;
    }

    const padX = 18;
    const startY = 36;
    const rowH = Math.min(44, Math.max(28, (h - startY - 12) / rows.length));
    const hits = [];

    // Header strip
    const tgtDisp = tel.target_char ? fmtToken(tel.target_char, false) : '?';
    ctx.fillStyle = '#a3a9b8';
    ctx.font = '500 10.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.fillText('Depth (norm_f → W_head)', padX + 4, 20);
    ctx.fillText(`True Target '${tgtDisp}' P / Rank`, padX + w * 0.16, 20);
    ctx.fillText('Entropy H(P)', padX + w * 0.39, 20);
    ctx.fillText('Layer Top-5 Intermediate Candidates', padX + w * 0.54, 20);

    const maxEnt = Math.log2(98);

    rows.forEach((row, idx) => {
      const y = startY + idx * rowH;
      const boxH = rowH - 5;
      const midY = y + boxH / 2 + 3.5;

      const isTop1Target = row.target_rank === 1;
      ctx.fillStyle = isTop1Target ? 'rgba(76, 195, 138, 0.08)' : '#141822';
      ctx.strokeStyle = isTop1Target ? 'rgba(76, 195, 138, 0.32)' : 'rgba(238,240,245,0.06)';
      ctx.lineWidth = 1;
      roundRect(ctx, padX, y, w - padX * 2, boxH, 5);
      ctx.fill();
      ctx.stroke();

      // Depth label
      ctx.fillStyle = idx === rows.length - 1 ? '#60a5fa' : '#eef0f5';
      ctx.font = '500 11px "Inter", sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(row.label, padX + 10, midY);

      // Target prob bar + rank pill
      const xTgt = padX + w * 0.16;
      const tBarW = Math.min(130, w * 0.11);
      const tP = Math.min(1, Math.max(0, row.target_prob || 0));
      ctx.fillStyle = '#232836';
      roundRect(ctx, xTgt, midY - 6, tBarW, 6, 3);
      ctx.fill();
      ctx.fillStyle = isTop1Target ? '#4cc38a' : (row.target_rank <= 5 ? '#3b82f6' : '#f59e0b');
      roundRect(ctx, xTgt, midY - 6, Math.max(2, tBarW * tP), 6, 3);
      ctx.fill();

      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.fillStyle = isTop1Target ? '#4cc38a' : '#eef0f5';
      ctx.fillText(`${(tP * 100).toFixed(1)}% · #${row.target_rank}`, xTgt + tBarW + 10, midY);

      // Entropy collapse bar
      const xEnt = padX + w * 0.39;
      const eBarW = Math.min(100, w * 0.075);
      const eFrac = Math.min(1, Math.max(0, (row.entropy || 0) / maxEnt));
      ctx.fillStyle = '#232836';
      roundRect(ctx, xEnt, midY - 6, eBarW, 6, 3);
      ctx.fill();
      ctx.fillStyle = '#a78bfa';
      roundRect(ctx, xEnt, midY - 6, Math.max(2, eBarW * eFrac), 6, 3);
      ctx.fill();
      ctx.fillStyle = '#a3a9b8';
      ctx.fillText(`${Number(row.entropy || 0).toFixed(2)}b`, xEnt + eBarW + 8, midY);

      // Top-5 token pills at this depth
      let chipX = padX + w * 0.54;
      const chipW = Math.max(66, Math.min(96, (w * 0.42) / 5 - 6));
      (row.top5 || []).forEach((cand) => {
        ctx.fillStyle = cand.is_target ? 'rgba(76, 195, 138, 0.20)' : '#0d1018';
        ctx.strokeStyle = cand.is_target ? '#4cc38a' : 'rgba(238,240,245,0.12)';
        ctx.lineWidth = 1;
        roundRect(ctx, chipX, y + 4, chipW, boxH - 8, 4);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = cand.is_target ? '#4cc38a' : '#eef0f5';
        ctx.font = '10px "JetBrains Mono", monospace';
        ctx.textAlign = 'center';
        ctx.fillText(`${fmtToken(cand.char, true)} ${(cand.prob * 100).toFixed(0)}%`, chipX + chipW / 2, midY);
        chipX += chipW + 6;
      });

      hits.push({
        x: padX, y, w: w - padX * 2, h: boxH,
        lines: [
          `${row.label} Logit Lens`,
          `Target '${tgtDisp}': ${(tP * 100).toFixed(2)}% (rank #${row.target_rank})`,
          `Top-1: '${fmtToken(row.top1_char, false)}' (${(row.top1_prob * 100).toFixed(1)}%) · H=${Number(row.entropy || 0).toFixed(2)}b`,
        ],
      });
    });

    state.hitLensRows = hits;
  }

  // ── Canvas 1d: Weight Norms, Grads, AdamW √v RMS, Sparsity & ΔW/W ─────────
  function drawLayerStatsView(ctx, w, h, tel) {
    state.hitNodes = [];
    state.hitAttnCells = [];
    state.hitLensRows = [];
    state.hitEmbedPts = [];
    const stats = tel.layer_stats || [];
    if (!stats.length) {
      ctx.fillStyle = '#7a8296';
      ctx.font = '13px "Inter", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Waiting for parameter statistics…', w / 2, h / 2);
      return;
    }

    const maxW = Math.max(1, ...stats.map((s) => s.weight_norm || 0));
    const maxG = Math.max(0.05, ...stats.map((s) => s.grad_norm || 0));
    const twoCol = stats.length > 9;
    const cols = twoCol ? 2 : 1;
    const padX = 14;
    const colGap = 14;
    const colW = (w - padX * 2 - (cols - 1) * colGap) / cols;
    const rowsPerCol = Math.ceil(stats.length / cols);
    const startY = 30;
    const rowH = Math.min(38, Math.max(22, (h - startY - 8) / rowsPerCol));

    for (let c = 0; c < cols; c++) {
      const ox = padX + c * (colW + colGap);
      ctx.fillStyle = '#7a8296';
      ctx.font = '9.5px "JetBrains Mono", monospace';
      ctx.textAlign = 'left';
      ctx.fillText('Module', ox + 6, 18);
      ctx.fillText('||W||', ox + colW * 0.25, 18);
      ctx.fillText('||∇W||', ox + colW * 0.48, 18);
      ctx.fillText('AdamW √v', ox + colW * 0.69, 18);
      ctx.fillText('Zero%', ox + colW * 0.82, 18);
      ctx.textAlign = 'right';
      ctx.fillText('ΔW/W', ox + colW - 6, 18);
      ctx.textAlign = 'left';
    }

    const barMax = Math.max(20, Math.round(colW * 0.11));

    stats.forEach((st, idx) => {
      const col = twoCol ? (idx < rowsPerCol ? 0 : 1) : 0;
      const r = twoCol ? (idx < rowsPerCol ? idx : idx - rowsPerCol) : idx;
      const ox = padX + col * (colW + colGap);
      const y = startY + r * rowH;

      ctx.fillStyle = '#141822';
      ctx.strokeStyle = 'rgba(238,240,245,0.06)';
      ctx.lineWidth = 1;
      roundRect(ctx, ox, y, colW, rowH - 4, 5);
      ctx.fill();
      ctx.stroke();

      const midY = y + (rowH - 4) / 2 + 3.5;
      ctx.fillStyle = '#eef0f5';
      ctx.font = twoCol ? '500 10.5px "Inter", sans-serif' : '500 11.5px "Inter", sans-serif';
      ctx.fillText(st.name, ox + 6, midY);

      const xW = ox + colW * 0.25;
      ctx.fillStyle = '#232836';
      roundRect(ctx, xW, midY - 5, barMax, 5, 2.5);
      ctx.fill();
      ctx.fillStyle = '#3b82f6';
      roundRect(ctx, xW, midY - 5, Math.max(2, (st.weight_norm / maxW) * barMax), 5, 2.5);
      ctx.fill();
      ctx.fillStyle = '#a3a9b8';
      ctx.font = '9.5px "JetBrains Mono", monospace';
      ctx.fillText(Number(st.weight_norm || 0).toFixed(1), xW + barMax + 4, midY);

      const xG = ox + colW * 0.48;
      ctx.fillStyle = '#232836';
      roundRect(ctx, xG, midY - 5, barMax, 5, 2.5);
      ctx.fill();
      ctx.fillStyle = '#f59e0b';
      roundRect(ctx, xG, midY - 5, Math.max(2, (st.grad_norm / maxG) * barMax), 5, 2.5);
      ctx.fill();
      ctx.fillStyle = '#a3a9b8';
      ctx.fillText(Number(st.grad_norm || 0).toFixed(2), xG + barMax + 4, midY);

      ctx.fillStyle = '#a78bfa';
      ctx.fillText(Number(st.adam_v_rms || 0).toExponential(0), ox + colW * 0.69, midY);

      ctx.fillStyle = '#7a8296';
      ctx.fillText(`${Number(st.sparsity_pct || 0).toFixed(0)}%`, ox + colW * 0.82, midY);

      ctx.fillStyle = '#4cc38a';
      ctx.textAlign = 'right';
      ctx.fillText(Number(st.update_ratio || 0).toExponential(0), ox + colW - 6, midY);
      ctx.textAlign = 'left';
    });
  }

  // ── Canvas 1e: Real 2D SVD/PCA of Learned 98-Token Embeddings ──────────────
  function drawEmbeddingPcaView(ctx, w, h, tel) {
    state.hitNodes = [];
    state.hitAttnCells = [];
    state.hitLensRows = [];
    const pca = tel.embedding_pca || {};
    const pts = pca.points || [];
    if (!pts.length) {
      ctx.fillStyle = '#7a8296';
      ctx.font = '13px "Inter", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Computing 2D SVD of token embedding matrix…', w / 2, h / 2);
      return;
    }

    const pad = { l: 48, r: 48, t: 38, b: 30 };
    const cw = w - pad.l - pad.r;
    const ch = h - pad.t - pad.b;

    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const spanX = Math.max(0.05, maxX - minX);
    const spanY = Math.max(0.05, maxY - minY);

    const toPx = (p) => ({
      sx: pad.l + ((p.x - minX) / spanX) * cw,
      sy: pad.t + ((maxY - p.y) / spanY) * ch,
    });

    // Zero crosshairs
    const zx = pad.l + ((0 - minX) / spanX) * cw;
    const zy = pad.t + ((maxY - 0) / spanY) * ch;
    ctx.strokeStyle = 'rgba(238,240,245,0.08)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (zx >= pad.l && zx <= w - pad.r) {
      ctx.moveTo(zx, pad.t);
      ctx.lineTo(zx, h - pad.b);
    }
    if (zy >= pad.t && zy <= h - pad.b) {
      ctx.moveTo(pad.l, zy);
      ctx.lineTo(w - pad.r, zy);
    }
    ctx.stroke();

    // Header + Legend
    const vr = pca.var_pct || [0, 0];
    ctx.fillStyle = '#a3a9b8';
    ctx.font = '500 10.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.fillText(`Token Embeddings SVD (98×96 → 2D) · PC1 ${vr[0]}% · PC2 ${vr[1]}% var`, pad.l, 20);

    const cats = [
      ['lower', 'a-z'], ['upper', 'A-Z'], ['digit', '0-9'], ['punct', 'punct'], ['space', 'ws'],
    ];
    let lx = w - pad.r - 290;
    cats.forEach(([cKey, cLbl]) => {
      ctx.fillStyle = CAT_COLORS[cKey];
      ctx.beginPath();
      ctx.arc(lx, 17, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#7a8296';
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.fillText(cLbl, lx + 8, 20);
      lx += 56;
    });

    const ctxSet = new Set(pca.ctx_ids || []);
    const predSet = new Set(pca.pred_ids || []);
    const hits = [];

    // Trajectory connecting recent context tokens
    const ctxIds = pca.ctx_ids || [];
    if (ctxIds.length > 1) {
      ctx.strokeStyle = 'rgba(59, 130, 246, 0.35)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctxIds.forEach((tid, idx) => {
        const pt = pts[tid];
        if (!pt) return;
        const { sx, sy } = toPx(pt);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    pts.forEach((p) => {
      const { sx, sy } = toPx(p);
      const isCtx = ctxSet.has(p.id);
      const isPred = predSet.has(p.id);
      const col = CAT_COLORS[p.cat] || '#64748b';
      const r = (isCtx || isPred) ? 6.5 : 4.2;

      if (isPred || isCtx) {
        ctx.strokeStyle = isPred ? '#4cc38a' : '#3b82f6';
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(sx, sy, r + 3.2, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = (isPred || isCtx) ? '#eef0f5' : '#a3a9b8';
      ctx.font = (isPred || isCtx) ? '600 10.5px "JetBrains Mono", monospace' : '9.5px "JetBrains Mono", monospace';
      ctx.textAlign = 'left';
      ctx.fillText(fmtToken(p.char, true), sx + r + 3, sy + 3);

      hits.push({
        x: sx, y: sy, r: 10,
        lines: [
          `Token '${fmtToken(p.char, false)}' (id ${p.id}, ${p.cat})`,
          `PC1=${p.x.toFixed(3)} · PC2=${p.y.toFixed(3)}`,
          isPred ? 'Active top-5 prediction candidate' : (isCtx ? 'In current context tail' : 'Learned vocabulary vector'),
        ],
      });
    });

    state.hitEmbedPts = hits;
  }

  // ── Canvas 2: Dual-Mode Training Progression Chart ─────────────────────────
  function drawChart() {
    const { ctx, w, h } = resizeCanvas($('chartCanvas'), $('chartWrap'));
    ctx.clearRect(0, 0, w, h);

    const hist = (state.tel && state.tel.loss_history) || [];
    if (hist.length < 2) {
      ctx.fillStyle = '#7a8296';
      ctx.font = '12px "Inter", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Collecting real PyTorch training steps…', w / 2, h / 2);
      return;
    }

    const pad = { l: 42, r: 46, t: 16, b: 24 };
    const cw = w - pad.l - pad.r;
    const ch = h - pad.t - pad.b;

    if (state.chartMode === 'grad') {
      const gVals = hist.map((d) => Number(d.grad_norm || 0));
      const maxG = Math.max(1.4, ...gVals) * 1.05;
      const lrVals = hist.map((d) => Number(d.lr || 0) * 1000.0);
      const maxLr = Math.max(2.6, ...lrVals);

      ctx.strokeStyle = 'rgba(238, 240, 245, 0.06)';
      ctx.lineWidth = 1;
      ctx.font = '10px "JetBrains Mono", monospace';
      for (let i = 0; i <= 4; i++) {
        const y = pad.t + (ch * i) / 4;
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(w - pad.r, y);
        ctx.stroke();
        ctx.fillStyle = '#7a8296';
        ctx.textAlign = 'right';
        ctx.fillText((maxG * (1 - i / 4)).toFixed(2), pad.l - 6, y + 3);
        ctx.textAlign = 'left';
        ctx.fillText(`${(maxLr * (1 - i / 4)).toFixed(1)}m`, w - pad.r + 6, y + 3);
      }

      // Clip threshold line (1.0)
      const clipY = pad.t + ((maxG - 1.0) / maxG) * ch;
      ctx.strokeStyle = 'rgba(229, 72, 77, 0.5)';
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(pad.l, clipY);
      ctx.lineTo(w - pad.r, clipY);
      ctx.stroke();
      ctx.setLineDash([]);

      const pts = hist.map((d, idx) => ({
        x: pad.l + (cw * idx) / (hist.length - 1),
        yG: pad.t + ((maxG - Math.min(maxG, Number(d.grad_norm || 0))) / maxG) * ch,
        yLr: pad.t + ((maxLr - Number(d.lr || 0) * 1000.0) / maxLr) * ch,
        yEma: pad.t + ((maxG - Math.min(maxG, Number(d.grad_norm || 0))) / maxG) * ch,
        data: d,
      }));
      state.chartPoints = pts;

      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      pts.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt.x, pt.yG) : ctx.lineTo(pt.x, pt.yG)));
      ctx.stroke();

      ctx.strokeStyle = '#3b82f6';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      pts.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt.x, pt.yLr) : ctx.lineTo(pt.x, pt.yLr)));
      ctx.stroke();

      ctx.fillStyle = '#7a8296';
      ctx.textAlign = 'left';
      ctx.fillText(`step ${hist[0].step}`, pad.l, h - 6);
      ctx.textAlign = 'right';
      ctx.fillText(`step ${hist[hist.length - 1].step}`, w - pad.r, h - 6);
      drawChartCrosshair(ctx, w, h, pad, pts, true);
      return;
    }

    const allLosses = hist.flatMap((d) => [d.loss, d.ema_loss, d.val_loss].filter((v) => v != null));
    const maxLoss = Math.max(4.65, ...allLosses);
    const minLoss = Math.max(0, Math.min(...allLosses) - 0.15);
    const lossSpan = Math.max(0.4, maxLoss - minLoss);

    ctx.strokeStyle = 'rgba(238, 240, 245, 0.06)';
    ctx.lineWidth = 1;
    ctx.font = '10px "JetBrains Mono", monospace';
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (ch * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();

      const lVal = maxLoss - (lossSpan * i) / 4;
      ctx.fillStyle = '#7a8296';
      ctx.textAlign = 'right';
      ctx.fillText(lVal.toFixed(2), pad.l - 6, y + 3);

      const accVal = 100 - i * 25;
      ctx.textAlign = 'left';
      ctx.fillText(`${accVal}%`, w - pad.r + 6, y + 3);
    }

    const pts = hist.map((d, idx) => {
      const x = pad.l + (cw * idx) / (hist.length - 1);
      const yRaw = pad.t + ((maxLoss - d.loss) / lossSpan) * ch;
      const yEma = pad.t + ((maxLoss - d.ema_loss) / lossSpan) * ch;
      const yVal = d.val_loss != null ? pad.t + ((maxLoss - d.val_loss) / lossSpan) * ch : null;
      const yAcc = pad.t + ((100 - d.acc) / 100) * ch;
      return { x, yRaw, yEma, yVal, yAcc, data: d };
    });
    state.chartPoints = pts;

    // 1. Batch loss
    ctx.strokeStyle = 'rgba(163, 169, 184, 0.25)';
    ctx.lineWidth = 1.0;
    ctx.beginPath();
    pts.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt.x, pt.yRaw) : ctx.lineTo(pt.x, pt.yRaw)));
    ctx.stroke();

    // 2. Accuracy %
    ctx.strokeStyle = 'rgba(76, 195, 138, 0.78)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    pts.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt.x, pt.yAcc) : ctx.lineTo(pt.x, pt.yAcc)));
    ctx.stroke();
    ctx.setLineDash([]);

    // 3. Held-out validation loss
    const valPts = pts.filter((pt) => pt.yVal !== null);
    if (valPts.length >= 2) {
      ctx.strokeStyle = '#a78bfa';
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      valPts.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt.x, pt.yVal) : ctx.lineTo(pt.x, pt.yVal)));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 4. EMA loss
    ctx.strokeStyle = '#3b82f6';
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt.x, pt.yEma) : ctx.lineTo(pt.x, pt.yEma)));
    ctx.stroke();

    // X-axis step labels
    ctx.fillStyle = '#7a8296';
    ctx.textAlign = 'left';
    ctx.fillText(`step ${hist[0].step}`, pad.l, h - 6);
    ctx.textAlign = 'right';
    ctx.fillText(`step ${hist[hist.length - 1].step}`, w - pad.r, h - 6);

    drawChartCrosshair(ctx, w, h, pad, pts, false);
  }

  function drawChartCrosshair(ctx, w, h, pad, pts, isGradMode) {
    if (state.chartHoverX === null) return;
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
      ctx.strokeStyle = 'rgba(238, 240, 245, 0.22)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(nearest.x, pad.t);
      ctx.lineTo(nearest.x, h - pad.b);
      ctx.stroke();

      ctx.fillStyle = isGradMode ? '#f59e0b' : '#3b82f6';
      ctx.beginPath();
      ctx.arc(nearest.x, isGradMode ? nearest.yG : nearest.yEma, 3.5, 0, Math.PI * 2);
      ctx.fill();

      const tip = $('chartTip');
      tip.innerHTML = isGradMode
        ? [
            `Step ${fmtNum(nearest.data.step)}`,
            `Grad ‖∇‖: ${Number(nearest.data.grad_norm || 0).toFixed(3)}`,
            `LR: ${Number(nearest.data.lr || 0).toExponential(2)}`,
            `EMA loss: ${nearest.data.ema_loss.toFixed(3)}`,
          ].join('<br>')
        : [
            `Step ${fmtNum(nearest.data.step)}`,
            `EMA loss: ${nearest.data.ema_loss.toFixed(3)}`,
            `Batch loss: ${nearest.data.loss.toFixed(3)}`,
            nearest.data.val_loss != null ? `Val loss: ${Number(nearest.data.val_loss).toFixed(3)}` : null,
            `Accuracy: ${nearest.data.acc.toFixed(1)}%`,
          ].filter(Boolean).join('<br>');
      tip.classList.remove('hidden');
      const tx = Math.min(w - 150, Math.max(10, nearest.x + 12));
      tip.style.left = `${tx}px`;
      tip.style.top = `${Math.max(8, (isGradMode ? nearest.yG : nearest.yEma) - 28)}px`;
    } else {
      hideTip($('chartTip'));
    }
  }

  // ── Canvas 3: Source Distribution Donut ────────────────────────────────────
  function drawSourceDonut(tel) {
    const { ctx, w, h } = resizeCanvas($('srcCanvas'), $('srcChartWrap'));
    ctx.clearRect(0, 0, w, h);

    const counts = (tel.crawler || {}).source_counts || {};
    const entries = Object.entries(counts).filter(([, v]) => v > 0);
    if (!entries.length) {
      ctx.fillStyle = '#7a8296';
      ctx.font = '12px "Inter", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Fetching curated corpus…', w / 2, h / 2);
      return;
    }

    const total = entries.reduce((s, [, v]) => s + v, 0);
    const cx = w / 2;
    const cy = h / 2;
    const outerR = Math.max(24, Math.min(cx, cy) - 14);
    const innerR = outerR * 0.56;

    let angle = -Math.PI / 2;
    entries.sort((a, b) => b[1] - a[1]).forEach(([src, cnt]) => {
      const sweep = (cnt / total) * Math.PI * 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, outerR, angle, angle + sweep);
      ctx.closePath();
      ctx.fillStyle = SRC_COLORS[src] || '#64748b';
      ctx.fill();
      angle += sweep;
    });

    ctx.beginPath();
    ctx.arc(cx, cy, innerR, 0, Math.PI * 2);
    ctx.fillStyle = '#07080d';
    ctx.fill();

    ctx.fillStyle = '#eef0f5';
    ctx.font = '600 18px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(String(total), cx, cy + 4);
    ctx.fillStyle = '#7a8296';
    ctx.font = '10.5px "Inter", sans-serif';
    ctx.fillText('pages', cx, cy + 19);
  }

  // ── Hover Tooltips ─────────────────────────────────────────────────────────
  function showTip(el, lines, mx, my, bounds) {
    el.innerHTML = lines.map(escHtml).join('<br>');
    el.classList.remove('hidden');
    const left = Math.min(bounds.width - 190, Math.max(8, mx + 12));
    const top = Math.min(bounds.height - 72, Math.max(8, my - 12));
    el.style.left = `${left}px`;
    el.style.top = `${top}px`;
  }

  function hideTip(el) {
    el.classList.add('hidden');
  }

  $('netCanvas').addEventListener('mousemove', (e) => {
    const rect = $('netCanvas').getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const tip = $('netTip');

    if (state.visMode === 'graph') {
      $('netCanvas').style.cursor = 'default';
      for (const n of state.hitNodes) {
        const dx = mx - n.x;
        const dy = my - n.y;
        if (dx * dx + dy * dy <= n.r * n.r) {
          state.hoveredNode = { colIdx: n.colIdx, nodeIdx: n.nodeIdx };
          $('netCanvas').style.cursor = 'pointer';
          showTip(tip, n.lines, mx, my, rect);
          return;
        }
      }
      state.hoveredNode = null;
    } else if (state.visMode === 'attention') {
      for (const c of state.hitAttnCells) {
        if (mx >= c.x && mx <= c.x + c.s && my >= c.y && my <= c.y + c.s) {
          showTip(tip, c.lines, mx, my, rect);
          return;
        }
      }
    } else if (state.visMode === 'lens') {
      for (const r of state.hitLensRows) {
        if (mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h) {
          showTip(tip, r.lines, mx, my, rect);
          return;
        }
      }
    } else if (state.visMode === 'embed') {
      for (const p of state.hitEmbedPts) {
        const dx = mx - p.x;
        const dy = my - p.y;
        if (dx * dx + dy * dy <= p.r * p.r) {
          showTip(tip, p.lines, mx, my, rect);
          return;
        }
      }
    }
    hideTip(tip);
  });

  $('netCanvas').addEventListener('click', (e) => {
    if (state.visMode !== 'graph') return;
    const rect = $('netCanvas').getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    for (const n of state.hitNodes) {
      const dx = mx - n.x;
      const dy = my - n.y;
      if (dx * dx + dy * dy <= n.r * n.r) {
        if (state.pinnedNode && state.pinnedNode.colIdx === n.colIdx && state.pinnedNode.nodeIdx === n.nodeIdx) {
          state.pinnedNode = null;
        } else {
          state.pinnedNode = { colIdx: n.colIdx, nodeIdx: n.nodeIdx, label: n.label };
        }
        return;
      }
    }
    state.pinnedNode = null;
  });

  $('netCanvas').addEventListener('mouseleave', () => {
    state.hoveredNode = null;
    hideTip($('netTip'));
  });

  $('chartCanvas').addEventListener('mousemove', (e) => {
    const rect = $('chartCanvas').getBoundingClientRect();
    state.chartHoverX = e.clientX - rect.left;
    drawChart();
  });

  $('chartCanvas').addEventListener('mouseleave', () => {
    state.chartHoverX = null;
    hideTip($('chartTip'));
    drawChart();
  });

  // ── Render & WebSocket Loop ────────────────────────────────────────────────
  function animate(now) {
    drawNetworkScene(now);
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);

  new ResizeObserver(() => {
    drawChart();
    if (state.tel) drawSourceDonut(state.tel);
  }).observe($('chartWrap'));

  function connectWS() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onmessage = (event) => {
      try {
        const payload = JSON.parse(event.data);
        if (payload && payload.type === 'telemetry') {
          applyTelemetry(payload);
        }
      } catch (_) {
        // ignore malformed packet
      }
    };
    ws.onclose = () => {
      $('statusDot').className = 'dot reconnecting';
      $('statusText').textContent = 'Reconnecting…';
      setTimeout(connectWS, 1500);
    };
  }

  // ── Applied AI Workbench (4 Real Tools) ────────────────────────────────────
  let lastSuggestion = '';
  let compTimer = null;
  let digestLoadedOnce = false;

  function syncToolsState(tel) {
    const l = (tel && tel.lora) || null;
    if (l && $('loraStatusBadge')) {
      $('loraStatusBadge').textContent = l.status || 'unloaded';
      if ($('loraAutoChk')) $('loraAutoChk').checked = Boolean(l.auto_train);
      if ($('loraLoadBtn')) {
        $('loraLoadBtn').disabled = (l.status === 'loading' || l.status === 'ready' || l.status === 'training');
        $('loraLoadBtn').textContent = l.status === 'loading' ? 'Loading (~270MB)…'
          : (l.status === 'ready' || l.status === 'training' ? 'SmolLM2 Ready' : 'Load SmolLM2-135M');
      }
      if ($('loraTrainBtn')) {
        $('loraTrainBtn').disabled = (l.status !== 'ready');
      }
      const lossStr = l.ema_loss != null ? ` · loss ${Number(l.ema_loss).toFixed(3)}` : '';
      if ($('loraLossMeta')) $('loraLossMeta').textContent = `step ${fmtNum(l.step || 0)}${lossStr} · ΔW ${Number(l.adapter_norm || 0).toFixed(3)}`;
      if ($('loraMeta') && l.adapter_params) {
        $('loraMeta').textContent = `SmolLM2-135M · LoRA ${fmtNum(l.adapter_params)}/${fmtNum(l.base_params)} params`;
      }
      if (l.error && $('loraStatusBadge')) $('loraStatusBadge').title = l.error;
    }
    const as = (tel && tel.archive_stats) || null;
    if (as && $('archStatsMeta')) {
      $('archStatsMeta').textContent =
        `${fmtNum(as.total_docs || 0)} archived · ${fmtChars(as.total_chars || 0)} · SQLite ${Number(as.db_kb || 0).toFixed(0)} KB`;
    }
    if (tel && tel.bpe_experiment) {
      renderBpeState(tel.bpe_experiment);
    }
    if (tel && tel.code_benchmark) {
      renderCodeBenchBadge(tel.code_benchmark);
    }
    if (tel && tel.gemini) {
      renderGeminiState(tel.gemini);
    }
    if (tel && tel.grok) {
      renderGrokState(tel.grok);
    }
  }

  $('workspaceTab')?.addEventListener('click', (e) => {
    const seg = e.target.closest('[data-ws]');
    if (!seg) return;
    const ws = seg.dataset.ws;
    $('workspaceTab').querySelectorAll('.seg').forEach((b) => b.classList.toggle('active', b === seg));
    const isTools = ws === 'tools';
    $('observatoryView')?.classList.toggle('hidden', isTools);
    $('toolsView')?.classList.toggle('hidden', !isTools);
    if (isTools && !digestLoadedOnce) {
      digestLoadedOnce = true;
      loadArchiveDigest('');
      runAutocomplete();
    } else if (!isTools && state.tel) {
      drawNetworkScene(performance.now());
      drawChart();
    }
  });

  // Tool 1: SmolLM2 LoRA & Curated RAG
  let loraPoll = null;
  function pollLoraUntilSettled() {
    if (loraPoll) return;
    loraPoll = setInterval(async () => {
      try {
        const res = await fetch('/api/lora/state').then((r) => r.json());
        syncToolsState({ lora: res, archive_stats: state.tel?.archive_stats });
        if (res.status === 'ready' || res.status === 'error' || res.status === 'unloaded') {
          clearInterval(loraPoll);
          loraPoll = null;
        }
      } catch (_) {}
    }, 1500);
  }

  $('loraLoadBtn')?.addEventListener('click', async () => {
    $('loraStatusBadge').textContent = 'loading';
    await apiPost('/api/lora/load', {});
    pollLoraUntilSettled();
  });

  $('loraTrainBtn')?.addEventListener('click', async () => {
    $('loraStatusBadge').textContent = 'training';
    const res = await apiPost('/api/lora/train', { steps: 5 });
    if (res && res.state) syncToolsState({ lora: res.state });
    pollLoraUntilSettled();
  });

  $('loraAutoChk')?.addEventListener('change', async (e) => {
    const res = await apiPost('/api/lora/auto', { enabled: e.target.checked });
    if (res && res.state) syncToolsState({ lora: res.state });
  });

  $('ragPresets')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-rag]');
    if (!btn) return;
    $('ragInput').value = btn.dataset.rag || '';
    $('ragForm').dispatchEvent(new Event('submit'));
  });

  $('ragForm')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const q = $('ragInput').value.trim();
    if (!q) return;
    $('ragAnswer').innerHTML = '<span class="muted">Retrieving SQLite FTS5 sources &amp; verifying evidence…</span>';
    try {
      const res = await apiPost('/api/rag/ask', { query: q, top_k: 4, max_new_tokens: 140 });
      $('ragAnswer').textContent = res.answer || res.error || 'No response.';
      const msTxt = res.ms ? ` · ${res.ms} ms` : '';
      $('ragModelMeta').textContent = `${res.model_used || 'SQLite RAG'}${msTxt}`;
      const evBadge = $('ragEvidenceBadge');
      if (evBadge && res.evidence_level) {
        const lvl = res.evidence_level;
        const labels = {
          strong: 'Strong Evidence',
          moderate: 'Moderate Evidence',
          weak: 'Insufficient Evidence',
          none: 'No Evidence',
        };
        evBadge.className = `ev-badge ${lvl}`;
        evBadge.textContent = labels[lvl] || lvl;
      }
      const cits = res.citations || [];
      $('ragCitations').innerHTML = cits.map((c, idx) => renderSourceCard(c, `[${idx + 1}] `, `sim ${Number(c.score || 0).toFixed(2)}`)).join('')
        || '<div class="muted mono-sm">No supporting archive sources matched this query.</div>';
    } catch (_) {
      $('ragAnswer').textContent = 'RAG request failed.';
    }
  });

  function renderSourceCard(c, prefix = '', extraStat = '') {
    const pubTxt = c.published_at ? `Pub: ${escHtml(c.published_at)}` : 'Pub: n.d.';
    const retTxt = c.fetched_iso ? `Ret: ${escHtml(c.fetched_iso)}` : '';
    const licTxt = c.license ? `Lic: ${escHtml(c.license)}` : '';
    const hashTxt = c.content_hash ? `sha256:${escHtml(c.content_hash)}` : '';
    const bodyTxt = c.snippet || c.summary || '';
    return `
      <div class="tool-item">
        <div class="tool-item-head">
          <span style="color:${SRC_COLORS[c.source] || 'var(--acc)'}">${prefix}${escHtml(c.source)}</span>
          <span class="muted">${extraStat ? `${escHtml(extraStat)} · ` : ''}q=${Number(c.quality || 0).toFixed(2)}</span>
        </div>
        <a class="tool-item-title" href="${escHtml(c.url)}" target="_blank" rel="noopener">${escHtml(c.title)}</a>
        <div class="tool-item-snip">${escHtml(bodyTxt)}</div>
        <div class="attr-row">
          <span>${pubTxt}</span>
          ${retTxt ? `<span>${retTxt}</span>` : ''}
          ${licTxt ? `<span>${licTxt}</span>` : ''}
          ${hashTxt ? `<span>${hashTxt}</span>` : ''}
          <button type="button" class="btn-xs" style="margin-left:auto" data-remove-url="${escHtml(c.url)}" data-remove-id="${escHtml(c.id ?? '')}" title="Remove from archive &amp; retraining queue">Remove</button>
        </div>
      </div>`;
  }

  // Tool 2: Permanent Archive Search & Digest
  async function loadArchiveDigest(topic) {
    try {
      const res = await fetch(`/api/archive/digest?topic=${encodeURIComponent(topic || '')}&limit=40`).then((r) => r.json());
      const kws = res.keywords || [];
      $('archKeywords').innerHTML = kws.map((k) =>
        `<button type="button" class="chip-btn" data-arch-kw="${escHtml(k.term)}">${escHtml(k.term)} (${k.docs})</button>`
      ).join('');
      const items = res.highlights || [];
      $('archOutput').innerHTML = items.map((h) => renderSourceCard(h, '', fmtChars(h.chars))).join('')
        || '<div class="muted mono-sm">Archive empty.</div>';
    } catch (_) {}
  }

  $('archKeywords')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-arch-kw]');
    if (!btn) return;
    $('archSearchInput').value = btn.dataset.archKw || '';
    $('archSearchForm').dispatchEvent(new Event('submit'));
  });

  $('archDigestBtn')?.addEventListener('click', () => {
    loadArchiveDigest($('archSearchInput')?.value.trim() || '');
  });

  $('archSearchForm')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const q = $('archSearchInput').value.trim();
    const src = $('archSourceSel')?.value || '';
    if (!q) {
      loadArchiveDigest('');
      return;
    }
    try {
      const hits = await fetch(`/api/archive/search?q=${encodeURIComponent(q)}&limit=10&source=${encodeURIComponent(src)}`).then((r) => r.json());
      $('archOutput').innerHTML = (hits || []).map((h) => renderSourceCard(h, '', `score ${Number(h.score || 0).toFixed(2)}`)).join('')
        || '<div class="muted mono-sm">No matching documents in SQLite archive.</div>';
    } catch (_) {}
  });

  // Responsible Source Removal (deletes from SQLite FTS5 archive, corpus retraining queue, and crawl frontier)
  document.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-remove-url]');
    if (!btn) return;
    const url = btn.dataset.removeUrl || '';
    const docId = btn.dataset.removeId ? Number(btn.dataset.removeId) : null;
    btn.disabled = true;
    btn.textContent = 'Removing…';
    try {
      const res = await apiPost('/api/archive/remove', { doc_id: docId, url, block_future: true });
      if (res && res.ok) {
        const card = btn.closest('.tool-item');
        if (card) card.remove();
        loadArchiveDigest($('archSearchInput')?.value.trim() || '');
      }
    } catch (_) {
      btn.disabled = false;
      btn.textContent = 'Remove';
    }
  });

  // Tool 3: Perplexity Anomaly Scorer & Exact Lossless Compressor
  $('utilUseActiveBtn')?.addEventListener('click', () => {
    const active = state.tel?.active_doc?.preview || state.tel?.context_window || '';
    if (active) $('utilTextInp').value = active;
  });

  $('utilCorruptBtn')?.addEventListener('click', () => {
    $('utilTextInp').value =
      'Transformer self-attention weights scale dynamically across curated scientific literature.\n' +
      'PyTorch optimizes deep residual layers via gradient clipping and decoupled weight decay.\n' +
      'qzx99#!$@ GARBAGE_BINARY_CORRUPTION_0xFEEDFACE %^& zzq91 non_latin_drift\n' +
      'Evaluation on held-out validation splits prevents overfitting to recent web fetches.';
  });

  $('scoreBtn')?.addEventListener('click', async () => {
    const txt = $('utilTextInp').value;
    $('utilOutput').innerHTML = '<span class="muted">Scoring perplexity across WebNet EMA sliding windows…</span>';
    const res = await apiPost('/api/score', { text: txt });
    if (!res.ok) {
      $('utilOutput').textContent = res.error || 'Scoring failed.';
      return;
    }
    const vColor = res.verdict === 'clean-in-domain' ? 'var(--pos)'
      : (res.verdict === 'novel-or-mixed' ? 'var(--bwd)' : 'var(--neg)');
    const segs = (res.segments || []).map((s) => `
      <div class="seg-line ${s.anomaly ? 'bad' : 'ok'}">
        <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">L${s.line}: ${escHtml(s.text)}</span>
        <span style="flex:none">${s.bpc} bpc · PPL ${s.ppl}${s.anomaly ? ' ⚠' : ''}</span>
      </div>`).join('');
    $('utilOutput').innerHTML = `
      <div class="kpi-strip">
        <div class="kpi-mini"><div class="kpi-mini-lbl">Mean BPC</div><div class="kpi-mini-val">${res.bpc}</div></div>
        <div class="kpi-mini"><div class="kpi-mini-lbl">Perplexity</div><div class="kpi-mini-val">${res.perplexity}</div></div>
        <div class="kpi-mini"><div class="kpi-mini-lbl">Next-char Acc</div><div class="kpi-mini-val">${res.acc_pct}%</div></div>
        <div class="kpi-mini"><div class="kpi-mini-lbl">Verdict</div><div class="kpi-mini-val" style="font-size:11px;color:${vColor}">${escHtml(res.verdict)}</div></div>
      </div>
      ${segs}`;
  });

  $('compressBtn')?.addEventListener('click', async () => {
    const txt = $('utilTextInp').value;
    $('utilOutput').innerHTML = '<span class="muted">Running 32-bit neural arithmetic encode &amp; lossless roundtrip check…</span>';
    const res = await apiPost('/api/compress', { text: txt });
    if (!res.ok) {
      $('utilOutput').textContent = res.error || 'Compression failed.';
      return;
    }
    const rtCol = res.roundtrip_verified ? 'var(--pos)' : 'var(--neg)';
    $('utilOutput').innerHTML = `
      <div class="kpi-strip">
        <div class="kpi-mini"><div class="kpi-mini-lbl">Raw ASCII</div><div class="kpi-mini-val">${res.raw_bytes} B</div></div>
        <div class="kpi-mini"><div class="kpi-mini-lbl">zlib -9</div><div class="kpi-mini-val">${res.zlib_bytes} B</div></div>
        <div class="kpi-mini"><div class="kpi-mini-lbl">WebNet Codec</div><div class="kpi-mini-val" style="color:var(--acc)">${res.neural_bytes} B</div></div>
        <div class="kpi-mini"><div class="kpi-mini-lbl">Roundtrip</div><div class="kpi-mini-val" style="font-size:11px;color:${rtCol}">${res.roundtrip_verified ? '100% Exact' : 'Mismatch'}</div></div>
      </div>
      <div class="mono-sm">Ratio: ${res.ratio_vs_raw_pct}% of raw (${res.neural_bpc} bits/char · ${escHtml(res.vs_zlib)}) at step ${fmtNum(res.step)}</div>
      <div class="mono-sm" style="margin-top:4px;opacity:.75;word-break:break-all">Bitstream prefix (b64): ${escHtml(res.payload_b64_preview)}</div>`;
  });

  // Tool 4: Local Code/Notes Indexer & Private Ghost Autocomplete
  $('localIngestForm')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const p = $('localDirInput').value.trim();
    if (!p) return;
    $('localIngestOut').textContent = 'Scanning and indexing local files safely…';
    const res = await apiPost('/api/local/ingest', { path: p, max_files: 35 });
    $('localIngestOut').textContent = res.ok
      ? `Indexed ${res.ingested_count} files (${res.scanned} scanned, ${res.skipped} skipped) from ${res.directory}`
      : (res.error || 'Local ingestion failed.');
  });

  async function runAutocomplete() {
    const inp = $('compInput');
    if (!inp) return;
    const prefix = inp.value;
    if (!prefix.trim()) {
      lastSuggestion = '';
      $('compPreview').innerHTML = '<span class="muted">Type text above for inline completion…</span>';
      return;
    }
    const engine = $('compEngineSel')?.value || 'auto';
    try {
      const res = await apiPost('/api/complete', { prefix, engine, max_chars: 44, greedy: true });
      lastSuggestion = res.completion || '';
      if ($('compMeta')) $('compMeta').textContent = `${res.engine || 'webnet'} · ${res.ms || 0} ms`;
      $('compPreview').innerHTML =
        `<span class="ghost-typed">${escHtml(prefix.slice(-180))}</span><span class="ghost-sug">${escHtml(lastSuggestion)}</span>`;
    } catch (_) {}
  }

  $('compRunBtn')?.addEventListener('click', runAutocomplete);
  $('compInput')?.addEventListener('input', () => {
    if (compTimer) clearTimeout(compTimer);
    compTimer = setTimeout(runAutocomplete, 280);
  });
  $('compInput')?.addEventListener('keydown', (e) => {
    if (e.key === 'Tab' && lastSuggestion) {
      e.preventDefault();
      $('compInput').value += lastSuggestion;
      lastSuggestion = '';
      runAutocomplete();
    }
  });

  // Benchmark button & Tool 5: BPE vs Char Experimental Comparison
  $('benchRunBtn')?.addEventListener('click', async () => {
    const btn = $('benchRunBtn');
    if (btn) btn.disabled = true;
    try {
      const res = await apiPost('/api/benchmark/run', {});
      if (res && res.latest) {
        applyTelemetry({ ...(state.tel || {}), fixed_benchmark: res.latest, regression_alert: res.regression_alert });
      }
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  let bpePoll = null;
  function renderBpeState(st) {
    if (!st || !$('bpeStatusBadge')) return;
    $('bpeStatusBadge').textContent = st.status || 'idle';
    if ($('bpeAutoChk')) $('bpeAutoChk').checked = Boolean(st.auto_train);
    if ($('bpeRunBtn')) $('bpeRunBtn').disabled = (st.status === 'running');
    if ($('bpeStepMeta')) {
      const lTxt = st.ema_loss != null ? ` · token loss ${Number(st.ema_loss).toFixed(3)}` : '';
      $('bpeStepMeta').textContent = `step ${fmtNum(st.step || 0)} · vocab ${fmtNum(st.vocab_size || 2048)}${lTxt}`;
    }
    if (st.error && $('bpeOutput')) {
      $('bpeOutput').textContent = `BPE experiment error: ${st.error}`;
      return;
    }
    const c = st.comparison;
    if (!c || !$('bpeOutput')) return;
    const bpe = c.bpe || {};
    const ch = c.char || {};
    const domKeys = Object.keys(bpe.domains_bpb || {});
    const domRows = domKeys.map((dom) => {
      const bv = Number((bpe.domains_bpb || {})[dom] || 0);
      const cv = Number((ch.domains_bpb || {})[dom] || 0);
      return `<div class="bench-row" style="grid-template-columns:1.5fr 1fr 1fr .8fr">
        <span class="bench-dom">${escHtml(dom)}</span>
        <span class="bench-num">${cv.toFixed(3)} bpb</span>
        <span class="bench-num">${bv.toFixed(3)} bpb</span>
        <span class="bench-acc">${bv < cv ? 'BPE' : 'Char'}</span>
      </div>`;
    }).join('');
    $('bpeOutput').innerHTML = `
      <div class="kpi-strip">
        <div class="kpi-mini"><div class="kpi-mini-lbl">Char-98 Fixed BPB</div><div class="kpi-mini-val">${Number(ch.bpb || 0).toFixed(3)}</div><div class="mono-sm">step ${fmtNum(c.char_steps || 0)} · ${fmtNum(ch.params || 0)}p</div></div>
        <div class="kpi-mini"><div class="kpi-mini-lbl">BPE-2048 Fixed BPB</div><div class="kpi-mini-val" style="color:var(--acc)">${Number(bpe.bpb || 0).toFixed(3)}</div><div class="mono-sm">step ${fmtNum(c.bpe_steps || 0)} · ${fmtNum(bpe.params || 0)}p</div></div>
        <div class="kpi-mini"><div class="kpi-mini-lbl">Token Compression</div><div class="kpi-mini-val">${Number(bpe.chars_per_token || 1).toFixed(2)}×</div><div class="mono-sm">chars/token vs 1.0×</div></div>
        <div class="kpi-mini"><div class="kpi-mini-lbl">Lower BPB Winner</div><div class="kpi-mini-val" style="font-size:12px">${escHtml(c.winner_bpb || '--')}</div><div class="mono-sm">Δ ${Number(c.bpb_diff || 0).toFixed(3)} bpb</div></div>
      </div>
      <div class="bench-table" style="margin-bottom:8px">
        <div class="bench-head" style="grid-template-columns:1.5fr 1fr 1fr .8fr"><span>Fixed Domain</span><span style="text-align:right">Char-98 BPB</span><span style="text-align:right">BPE-2048 BPB</span><span style="text-align:right">Lead</span></div>
        ${domRows}
      </div>
      <div class="mono-sm" style="color:var(--t2)"><strong>BPE sample:</strong> ${escHtml(c.bpe_sample || '')}</div>
      <div class="mono-sm" style="color:var(--t3);margin-top:3px"><strong>Char sample:</strong> ${escHtml(c.char_sample || '')}</div>`;
  }

  function pollBpeUntilDone() {
    if (bpePoll) return;
    bpePoll = setInterval(async () => {
      try {
        const res = await fetch('/api/experiment/bpe/state').then((r) => r.json());
        renderBpeState(res);
        if (res.status !== 'running') {
          clearInterval(bpePoll);
          bpePoll = null;
        }
      } catch (_) {}
    }, 1500);
  }

  $('bpeRunBtn')?.addEventListener('click', async () => {
    if ($('bpeStatusBadge')) $('bpeStatusBadge').textContent = 'running';
    if ($('bpeRunBtn')) $('bpeRunBtn').disabled = true;
    await apiPost('/api/experiment/bpe/run', { steps: 35 });
    pollBpeUntilDone();
  });

  $('bpeAutoChk')?.addEventListener('change', async (e) => {
    const res = await apiPost('/api/experiment/bpe/auto', { enabled: e.target.checked });
    renderBpeState(res);
  });

  $('selfCrawlForm')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const q = $('selfCrawlInp')?.value.trim() || '';
    if (!q) return;
    $('selfCrawlInp').value = '';
    $('selfCrawlerSummary').textContent = `Queued "${q}" for robots.txt-compliant internet crawl…`;
    await apiPost('/api/crawl', { query: q });
  });

  $('selfFetchNowBtn')?.addEventListener('click', () => {
    apiPost('/api/control', { action: 'fetch_now' });
  });

  $('selfResetRunBtn')?.addEventListener('click', () => {
    apiPost('/api/control', { action: 'reset_crawl_run' });
  });

  function renderCodeBenchBadge(cb) {
    if (!cb || !$('codeBenchBadge')) return;
    const latest = cb.latest;
    if (!latest) {
      $('codeBenchBadge').textContent = `${Number(cb.best_pass_pct || 0).toFixed(0)}% best pass@1`;
      return;
    }
    $('codeBenchBadge').textContent = `${Number(latest.pass_at_1_pct || 0).toFixed(1)}% pass@1`;
    if ($('codeBenchMeta')) {
      $('codeBenchMeta').textContent =
        `${escHtml(latest.engine || 'engine')} · syntax ${Number(latest.syntax_ok_pct || 0).toFixed(0)}% · ${latest.passed_count || 0}/${latest.total || 12} passed (${latest.duration_sec || 0}s)`;
    }
  }

  $('codeAssistBtn')?.addEventListener('click', async () => {
    const task = $('codeTaskSel')?.value || 'generate';
    const prompt = $('codePromptInp')?.value.trim() || '';
    const code_context = $('codeCtxInp')?.value || '';
    const tests_code = $('codeTestsInp')?.value || '';
    const learn_if_verified = Boolean($('codeLearnChk')?.checked);
    $('codeOutput').innerHTML = '<span class="muted">Synthesizing code &amp; running real Python AST + unit-test verifier…</span>';
    try {
      const res = await apiPost('/api/code/assist', {
        task, prompt, code_context, tests_code, verify: true, learn_if_verified,
      });
      if (!res.ok) {
        $('codeOutput').textContent = res.error || 'Code assist failed.';
        return;
      }
      const v = res.verification;
      const vBadge = v
        ? `<span class="ev-badge ${v.tests_passed ? 'strong' : (v.syntax_ok ? 'moderate' : 'weak')}">` +
          `${v.tests_passed ? 'VERIFIED PASS' : (v.syntax_ok ? 'SYNTAX OK / TEST FAIL' : 'SYNTAX ERR')}` +
          `${res.learned_verified ? ' · LoRA LEARNED' : ''}</span>`
        : '';
      const errLine = v && !v.tests_passed && v.stderr ? `<div class="mono-sm" style="color:var(--neg);margin-top:6px">${escHtml(v.stderr)}</div>` : '';
      $('codeOutput').innerHTML =
        `<div class="tool-bar" style="margin-bottom:6px">${vBadge}<span class="mono-sm">${escHtml(res.model_used || '')}${res.ms ? ` · ${res.ms} ms` : ''}</span></div>` +
        `<pre class="mono" style="white-space:pre-wrap;margin:0">${escHtml(res.answer || '')}</pre>${errLine}`;
    } catch (_) {
      $('codeOutput').textContent = 'Request to /api/code/assist failed.';
    }
  });

  $('codeAnalyzeBtn')?.addEventListener('click', async () => {
    const code = $('codeCtxInp')?.value || '';
    const tests_code = $('codeTestsInp')?.value || '';
    if (!code.trim()) {
      $('codeOutput').textContent = 'Paste Python code in the left box to analyze & test.';
      return;
    }
    $('codeOutput').innerHTML = '<span class="muted">Running AST inspector, subprocess tests &amp; WebNet line scorer…</span>';
    const res = await apiPost('/api/code/analyze', { code, tests_code });
    const v = res.verification || {};
    const p = res.perplexity_score || {};
    const statusCls = v.tests_passed ? 'strong' : (v.syntax_ok ? 'moderate' : 'weak');
    $('codeOutput').innerHTML =
      `<div class="tool-bar" style="margin-bottom:6px"><span class="ev-badge ${statusCls}">${v.tests_passed ? 'AST & TESTS PASS' : (v.syntax_ok ? 'SYNTAX OK' : 'SYNTAX ERROR')}</span>` +
      `<span class="mono-sm">Functions: ${escHtml((v.functions || []).join(', ') || 'none')} · Branches: ${v.branches || 0}${p.ok ? ` · WebNet BPC: ${p.bpc}` : ''}</span></div>` +
      (v.stderr ? `<div class="mono-sm" style="color:var(--neg)">${escHtml(v.stderr)}</div>` : '<div class="mono-sm" style="color:var(--pos)">Clean syntax &amp; isolated execution verified.</div>');
  });

  let codeBenchPoll = null;
  function renderCodeBenchResults(cb) {
    if (!cb) return;
    renderCodeBenchBadge(cb);
    const l = cb.latest;
    if (!l || !$('codeOutput')) return;
    const rows = (l.problems || []).map((pr) =>
      `<span class="ev-badge ${pr.passed ? 'strong' : (pr.syntax_ok ? 'moderate' : 'weak')}" style="margin:2px">${escHtml(pr.fn_name)}: ${pr.passed ? 'PASS' : (pr.syntax_ok ? 'FAIL' : 'SYNTAX')}</span>`
    ).join('');
    $('codeOutput').innerHTML =
      `<div class="kpi-strip"><div class="kpi-mini"><div class="kpi-mini-lbl">Syntax OK</div><div class="kpi-mini-val">${Number(l.syntax_ok_pct || 0).toFixed(1)}%</div></div>` +
      `<div class="kpi-mini"><div class="kpi-mini-lbl">Real Pass@1</div><div class="kpi-mini-val" style="color:var(--pos)">${Number(l.pass_at_1_pct || 0).toFixed(1)}%</div></div>` +
      `<div class="kpi-mini"><div class="kpi-mini-lbl">Passed Tasks</div><div class="kpi-mini-val">${l.passed_count || 0}/${l.total || 12}</div></div>` +
      `<div class="kpi-mini"><div class="kpi-mini-lbl">Duration</div><div class="kpi-mini-val">${l.duration_sec || 0}s</div></div></div>` +
      `<div class="q-chips">${rows}</div>`;
  }

  $('codeBenchRunBtn')?.addEventListener('click', async () => {
    const btn = $('codeBenchRunBtn');
    if (btn) btn.disabled = true;
    $('codeOutput').innerHTML = '<span class="muted">Evaluating 12 locked Python unit-test tasks in isolated subprocesses…</span>';
    try {
      await apiPost('/api/code/benchmark/run', { engine: 'auto' });
      if (codeBenchPoll) clearInterval(codeBenchPoll);
      codeBenchPoll = setInterval(async () => {
        try {
          const st = await fetch('/api/code/benchmark').then((r) => r.json());
          if (st.status !== 'running') {
            clearInterval(codeBenchPoll);
            codeBenchPoll = null;
            if (btn) btn.disabled = false;
            if (st.error) {
              $('codeOutput').textContent = `Benchmark error: ${st.error}`;
            } else {
              renderCodeBenchResults(st);
            }
          }
        } catch (_) {}
      }, 1500);
    } catch (_) {
      $('codeOutput').textContent = 'Coding benchmark run failed.';
      if (btn) btn.disabled = false;
    }
  });

  // Load initial Research Assistant digest, autocomplete, and BPE state since it is default primary tab
  function renderGeminiState(g) {
    if (!g || !$('gemStatusBadge')) return;
    if (g.configured) {
      $('gemStatusBadge').className = 'ev-badge strong';
      $('gemStatusBadge').textContent = `Connected (${g.source || 'env'})`;
    } else {
      $('gemStatusBadge').className = 'ev-badge weak';
      $('gemStatusBadge').textContent = 'API key needed';
    }
    if ($('gemModelSel') && g.model) {
      $('gemModelSel').value = g.model;
    }
    if ($('gemMeta')) {
      $('gemMeta').textContent = `${g.model || 'gemini-2.5-flash'} · ${g.total_queries || 0} queries · ${g.total_tool_calls || 0} WebNet tool calls`;
    }
  }

  $('gemConfigForm')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const key = $('gemKeyInput')?.value.trim() || '';
    const model = $('gemModelSel')?.value || 'gemini-2.5-flash';
    const res = await apiPost('/api/gemini/config', { api_key: key, model, persist_env: true });
    if ($('gemKeyInput')) $('gemKeyInput').value = '';
    renderGeminiState(res);
  });

  $('gemPresets')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-gem]');
    if (!btn) return;
    $('gemAskInput').value = btn.dataset.gem || '';
    $('gemAskForm').dispatchEvent(new Event('submit'));
  });

  $('gemAskForm')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const prompt = $('gemAskInput')?.value.trim() || '';
    const model = $('gemModelSel')?.value || 'gemini-2.5-flash';
    if (!prompt) return;
    if ($('gemAskBtn')) $('gemAskBtn').disabled = true;
    $('gemAnswer').innerHTML = '<span class="muted">Google Gemini is calling WebNet v2 tools…</span>';
    $('gemTrace').innerHTML = '';
    try {
      const res = await apiPost('/api/gemini/ask', { prompt, model });
      if (!res.ok) {
        $('gemAnswer').textContent = res.error || 'Gemini call failed.';
      } else {
        $('gemAnswer').textContent = res.answer || 'Done.';
      }
      const trace = res.tool_trace || [];
      $('gemTrace').innerHTML = trace.map((t, i) => `
        <div class="tool-item">
          <div class="tool-item-head">
            <span style="color:var(--acc)">Tool #${i + 1}: ${escHtml(t.tool)}(${escHtml(JSON.stringify(t.args || {}))})</span>
            <span class="muted">${t.ms} ms</span>
          </div>
          <div class="tool-item-snip mono">${escHtml(t.preview || '')}</div>
        </div>`).join('');
      fetch('/api/gemini/state').then((r) => r.json()).then(renderGeminiState).catch(() => {});
    } catch (_) {
      $('gemAnswer').textContent = 'Request to /api/gemini/ask failed.';
    } finally {
      if ($('gemAskBtn')) $('gemAskBtn').disabled = false;
    }
  });

  function renderGrokState(gr) {
    if (!gr || !$('grokStatusBadge')) return;
    const st = gr.status || 'idle';
    const clsMap = {
      ready: 'strong',
      running: 'moderate',
      idle: gr.configured ? 'moderate' : 'weak',
      needs_credits: 'weak',
      error: 'weak',
    };
    $('grokStatusBadge').className = `ev-badge ${clsMap[st] || 'moderate'}`;
    $('grokStatusBadge').textContent = st === 'needs_credits'
      ? 'needs xAI credits'
      : (st === 'idle' && gr.configured ? `ready (${gr.source || 'env'})` : st);
    if ($('grokModelSel') && gr.model) $('grokModelSel').value = gr.model;
    if ($('grokAutoChk')) $('grokAutoChk').checked = Boolean(gr.auto_train);
    if ($('grokTrainBtn')) $('grokTrainBtn').disabled = (st === 'running');
    if ($('grokCycleMeta')) {
      $('grokCycleMeta').textContent = `${gr.cycles_completed || 0} cycles · ${gr.lessons_injected || 0} lessons`;
    }
    if (gr.error && $('grokAnswer') && st !== 'ready') {
      $('grokAnswer').textContent = gr.error;
    }
  }

  $('grokConfigForm')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const api_key = $('grokKeyInput')?.value.trim() || '';
    const model = $('grokModelSel')?.value || 'grok-3-mini';
    const res = await apiPost('/api/grok/config', { api_key, model, persist_env: true });
    if ($('grokKeyInput')) $('grokKeyInput').value = '';
    renderGrokState(res);
  });

  $('grokAutoChk')?.addEventListener('change', async (e) => {
    const res = await apiPost('/api/grok/auto', { enabled: e.target.checked });
    renderGrokState(res);
  });

  function renderGrokResult(res) {
    if (!res) return;
    if (res.state) renderGrokState(res.state);
    $('grokAnswer').textContent = res.ok ? (res.answer || 'Completed.') : (res.error || 'Grok error.');
    const trace = res.tool_trace || [];
    $('grokTrace').innerHTML = trace.map((t, i) => `
      <div class="tool-item">
        <div class="tool-item-head">
          <span style="color:var(--acc)">Grok Tool #${i + 1}: ${escHtml(t.tool)}(${escHtml(JSON.stringify(t.args || {}))})</span>
          <span class="muted">${t.ms} ms</span>
        </div>
        <div class="tool-item-snip mono">${escHtml(t.preview || '')}</div>
      </div>`).join('');
  }

  $('grokTrainBtn')?.addEventListener('click', async () => {
    const model = $('grokModelSel')?.value || 'grok-3-mini';
    $('grokTrainBtn').disabled = true;
    $('grokAnswer').innerHTML = '<span class="muted">Running Grok autonomous diagnostics &amp; training cycle…</span>';
    $('grokTrace').innerHTML = '';
    try {
      const res = await apiPost('/api/grok/train', { model });
      renderGrokResult(res);
    } finally {
      $('grokTrainBtn').disabled = false;
    }
  });

  $('grokAskForm')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const prompt = $('grokAskInput')?.value.trim() || '';
    const model = $('grokModelSel')?.value || 'grok-3-mini';
    if (!prompt) return;
    $('grokAskBtn').disabled = true;
    $('grokAnswer').innerHTML = '<span class="muted">xAI Grok is operating WebNet tools…</span>';
    $('grokTrace').innerHTML = '';
    try {
      const res = await apiPost('/api/grok/ask', { prompt, model });
      renderGrokResult(res);
    } finally {
      $('grokAskBtn').disabled = false;
    }
  });

  digestLoadedOnce = true;
  loadArchiveDigest('');
  runAutocomplete();
  fetch('/api/experiment/bpe/state').then((r) => r.json()).then(renderBpeState).catch(() => {});
  fetch('/api/gemini/state').then((r) => r.json()).then(renderGeminiState).catch(() => {});
  fetch('/api/grok/state').then((r) => r.json()).then(renderGrokState).catch(() => {});

  fetch('/api/state')
    .then((r) => r.json())
    .then((d) => applyTelemetry(d))
    .catch(() => {});

  connectWS();
})();
