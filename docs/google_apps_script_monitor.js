/**
 * Full-Featured 15-Minute Always-On Cloud Monitor in Google Apps Script (script.google.com).
 *
 * Renders the complete WebNet v2 visual report even when your Windows laptop is shut down:
 *   - Offline/Cloud Alert banner + 4 Executive KPI cards
 *   - 3 inline pure-JS dark-theme PNG charts/diagrams (Loss Trajectory, Domain Mastery, Architecture)
 *   - 0-100% Neural Network Mastery Breakdown bars (9 gauges)
 *   - Interactive-style HTML Pipeline & 4-Phase Execution Flowcharts
 *   - Model Internals, Optimizer & AI Bridges table (LoRA, BPE, Gemini, Grok)
 *   - Fixed 16-Doc Benchmark + Rolling Held-Out Validation tables
 *   - SQLite FTS5 Archive, Robots.txt Safeguards, Source Composition bars, Recent Docs & Crawler Events
 *
 * Setup (2 minutes):
 *   1. Open https://script.google.com -> paste this file into Code.gs and Ctrl+S to save.
 *   2. Project Settings -> Script Properties -> verify:
 *        HEARTBEAT_GIST_ID      = <your gist id>
 *        HEARTBEAT_GH_TOKEN     = <your github token with gist scope>
 *        REPORT_TO_EMAIL        = i.rishisharma2007@gmail.com
 *        GITHUB_DISPATCH_TOKEN  = <optional repo PAT with actions:write>
 *   3. Run `installCloudTrigger()` once (keeps the 15-min trigger active).
 *   4. Optionally select `testCloudEmailNow` and click Run to send a full visual test email right now.
 */

var GIST_FILENAME = "webnet_telemetry.json";
var GITHUB_REPO = "Rishisharma029/live-internet-neural-net";
var GITHUB_WORKFLOW = "cloud_progress_monitor.yml";
var DEDUP_MINUTES = 24;
var STALE_MINUTES = 15;

// Palette indices for compact 8-bit indexed PNG rendering (zero external dependencies)
var PNG_PALETTE = [
  [11, 17, 32],    // 0: bg navy
  [15, 23, 42],    // 1: card/header dark
  [30, 41, 59],    // 2: grid/border slate
  [51, 65, 85],    // 3: stroke mid-slate
  [100, 116, 139], // 4: muted gray/raw loss
  [148, 163, 184], // 5: light slate text
  [226, 232, 240], // 6: bright text
  [241, 245, 249], // 7: white-ish title
  [56, 189, 248],  // 8: cyan (EMA loss / laptop)
  [251, 191, 36],  // 9: amber (val loss / bench)
  [52, 211, 153],  // 10: emerald (live / acc)
  [16, 185, 129],  // 11: green bar
  [168, 85, 247],  // 12: purple (loss cut / model)
  [216, 180, 254], // 13: soft purple text
  [248, 113, 113], // 14: red (offline / random line)
  [192, 132, 252]  // 15: lavender accent
];

var FONT_5X7 = {
  " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
  "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
  "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
  "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
  "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
  "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
  "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
  "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
  "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
  "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
  "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
  "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
  "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
  "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
  "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
  "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
  "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
  "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
  "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
  "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
  "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
  "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
  "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
  "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
  "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
  "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
  "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
  "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
  "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
  "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
  "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
  "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
  "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
  "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
  "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
  "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
  "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
  ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
  ",": ["00000", "00000", "00000", "00000", "00110", "00100", "01000"],
  ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
  "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
  "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
  "/": ["00001", "00010", "00100", "00100", "01000", "10000", "00000"],
  "%": ["11001", "11010", "00100", "00100", "01011", "10011", "00000"],
  "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
  ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
  "&": ["01100", "10010", "10100", "01000", "10101", "10010", "01101"],
  "|": ["00100", "00100", "00100", "00100", "00100", "00100", "00100"],
  ">": ["10000", "01000", "00100", "00010", "00100", "01000", "10000"],
  "<": ["00010", "00100", "01000", "10000", "01000", "00100", "00010"],
  "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"]
};

var _CRC_TABLE = null;
function _crc32(bytes) {
  if (!_CRC_TABLE) {
    _CRC_TABLE = [];
    for (var n = 0; n < 256; n++) {
      var c = n;
      for (var k = 0; k < 8; k++) {
        c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
      }
      _CRC_TABLE[n] = c >>> 0;
    }
  }
  var crc = 0xffffffff;
  for (var i = 0; i < bytes.length; i++) {
    crc = _CRC_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function _adler32(bytes) {
  var a = 1;
  var b = 0;
  for (var i = 0; i < bytes.length; i++) {
    a = (a + bytes[i]) % 65521;
    b = (b + a) % 65521;
  }
  return ((b << 16) | a) >>> 0;
}

function _pushU32(arr, v) {
  arr.push((v >>> 24) & 0xff, (v >>> 16) & 0xff, (v >>> 8) & 0xff, v & 0xff);
}

function _makeChunk(tagStr, dataArr) {
  var body = [
    tagStr.charCodeAt(0), tagStr.charCodeAt(1), tagStr.charCodeAt(2), tagStr.charCodeAt(3)
  ].concat(dataArr);
  var out = [];
  _pushU32(out, dataArr.length);
  for (var i = 0; i < body.length; i++) out.push(body[i]);
  _pushU32(out, _crc32(body));
  return out;
}

function PixelCanvas(w, h, bgIdx) {
  this.w = w;
  this.h = h;
  this.buf = new Uint8Array(w * h);
  if (bgIdx) this.buf.fill(bgIdx);
}

PixelCanvas.prototype.px = function (x, y, colIdx) {
  var xx = Math.round(x);
  var yy = Math.round(y);
  if (xx >= 0 && yy >= 0 && xx < this.w && yy < this.h) {
    this.buf[yy * this.w + xx] = colIdx;
  }
};

PixelCanvas.prototype.fillRect = function (x, y, w, h, colIdx) {
  var x0 = Math.max(0, Math.floor(x));
  var y0 = Math.max(0, Math.floor(y));
  var x1 = Math.min(this.w, Math.floor(x + w));
  var y1 = Math.min(this.h, Math.floor(y + h));
  for (var yy = y0; yy < y1; yy++) {
    var base = yy * this.w;
    for (var xx = x0; xx < x1; xx++) {
      this.buf[base + xx] = colIdx;
    }
  }
};

PixelCanvas.prototype.strokeRect = function (x, y, w, h, colIdx, t) {
  var th = t || 1;
  this.fillRect(x, y, w, th, colIdx);
  this.fillRect(x, y + h - th, w, th, colIdx);
  this.fillRect(x, y, th, h, colIdx);
  this.fillRect(x + w - th, y, th, h, colIdx);
};

PixelCanvas.prototype.drawCircle = function (cx, cy, r, colIdx) {
  var r2 = r * r;
  for (var yy = Math.floor(cy - r); yy <= Math.ceil(cy + r); yy++) {
    for (var xx = Math.floor(cx - r); xx <= Math.ceil(cx + r); xx++) {
      var dx = xx - cx;
      var dy = yy - cy;
      if (dx * dx + dy * dy <= r2) this.px(xx, yy, colIdx);
    }
  }
};

PixelCanvas.prototype.drawLine = function (x0, y0, x1, y1, colIdx, thickness) {
  var dist = Math.hypot(x1 - x0, y1 - y0);
  var steps = Math.max(1, Math.ceil(dist * 1.4));
  var r = Math.max(0, Math.floor(((thickness || 1.5) - 1) / 2));
  for (var i = 0; i <= steps; i++) {
    var t = i / steps;
    var px = Math.round(x0 + (x1 - x0) * t);
    var py = Math.round(y0 + (y1 - y0) * t);
    for (var oy = -r; oy <= r; oy++) {
      for (var ox = -r; ox <= r; ox++) {
        this.px(px + ox, py + oy, colIdx);
      }
    }
  }
};

PixelCanvas.prototype.drawDashedH = function (x0, x1, y, colIdx, dash) {
  var d = dash || 6;
  for (var x = x0; x < x1; x += d * 2) {
    this.fillRect(x, y, Math.min(d, x1 - x), 1, colIdx);
  }
};

PixelCanvas.prototype.textWidth = function (txt, scale) {
  if (!txt) return 0;
  var sc = scale || 2;
  return String(txt).length * 6 * sc - sc;
};

PixelCanvas.prototype.drawText = function (x, y, txt, colIdx, scale) {
  var up = String(txt || "").toUpperCase();
  var sc = scale || 2;
  var cx = Math.floor(x);
  for (var i = 0; i < up.length; i++) {
    var glyph = FONT_5X7[up.charAt(i)] || FONT_5X7[" "];
    for (var r = 0; r < 7; r++) {
      var row = glyph[r];
      for (var c = 0; c < 5; c++) {
        if (row.charAt(c) === "1") {
          this.fillRect(cx + c * sc, y + r * sc, sc, sc, colIdx);
        }
      }
    }
    cx += 6 * sc;
  }
};

// Encode 4-bit indexed PNG (16 colors, 2 pixels/byte -> half size!) as base64 for fast native Java Blob decoding
PixelCanvas.prototype.toPngBase64 = function () {
  var rowBytes = Math.ceil(this.w / 2);
  var raw = new Uint8Array((rowBytes + 1) * this.h);
  for (var y = 0; y < this.h; y++) {
    var dst = y * (rowBytes + 1);
    raw[dst] = 0; // filter 0
    var srcBase = y * this.w;
    for (var x = 0; x < this.w; x += 2) {
      var p1 = this.buf[srcBase + x] & 0x0f;
      var p2 = (x + 1 < this.w) ? (this.buf[srcBase + x + 1] & 0x0f) : 0;
      raw[dst + 1 + (x >> 1)] = (p1 << 4) | p2;
    }
  }
  var zlibArr = [0x78, 0x01];
  var maxBlk = 65535;
  for (var off = 0; off < raw.length; off += maxBlk) {
    var end = Math.min(raw.length, off + maxBlk);
    var len = end - off;
    var isLast = end >= raw.length ? 1 : 0;
    zlibArr.push(isLast);
    zlibArr.push(len & 0xff, (len >>> 8) & 0xff);
    zlibArr.push((~len) & 0xff, ((~len) >>> 8) & 0xff);
    for (var j = off; j < end; j++) zlibArr.push(raw[j]);
  }
  _pushU32(zlibArr, _adler32(raw));

  var ihdr = [];
  _pushU32(ihdr, this.w);
  _pushU32(ihdr, this.h);
  ihdr.push(4, 3, 0, 0, 0); // 4-bit indexed color

  var plte = [];
  for (var p = 0; p < PNG_PALETTE.length; p++) {
    plte.push(PNG_PALETTE[p][0], PNG_PALETTE[p][1], PNG_PALETTE[p][2]);
  }

  var png = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
    .concat(_makeChunk("IHDR", ihdr))
    .concat(_makeChunk("PLTE", plte))
    .concat(_makeChunk("IDAT", zlibArr))
    .concat(_makeChunk("IEND", []));

  var b64Chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  var out = [];
  for (var k = 0; k < png.length; k += 3) {
    var b0 = png[k];
    var b1 = k + 1 < png.length ? png[k + 1] : 0;
    var b2 = k + 2 < png.length ? png[k + 2] : 0;
    var trip = (b0 << 16) | (b1 << 8) | b2;
    out.push(
      b64Chars.charAt((trip >>> 18) & 63),
      b64Chars.charAt((trip >>> 12) & 63),
      k + 1 < png.length ? b64Chars.charAt((trip >>> 6) & 63) : "=",
      k + 2 < png.length ? b64Chars.charAt(trip & 63) : "="
    );
  }
  return out.join("");
};

function renderLossChartPngBytes(snap) {
  var w = 760, h = 260;
  var c = new PixelCanvas(w, h, 0);
  c.strokeRect(0, 0, w, h, 2, 2);
  var st = snap.state || {};
  var bm = (snap.benchmark || st.fixed_benchmark || {}).latest || {};
  var hist = Array.isArray(st.loss_history) ? st.loss_history.slice() : [];
  if (hist.length < 2) {
    var s1 = Number(st.step || 1);
    hist = [
      { step: Math.max(0, s1 - 10), loss: Number(st.initial_loss || 4.585), ema_loss: Number(st.ema_loss || 4.585), val_loss: Number(st.val_loss || 4.585) },
      { step: s1, loss: Number(st.ema_loss || 2.0), ema_loss: Number(st.ema_loss || 2.0), val_loss: Number(st.val_loss || 2.0) }
    ];
  }

  c.fillRect(2, 2, w - 4, 40, 1);
  c.drawText(16, 15, "TRAINING LOSS & GENERALIZATION TRAJECTORY", 7, 2);
  var stepBadge = "STEP " + _fmtInt(st.step || 0);
  c.drawText(w - c.textWidth(stepBadge, 2) - 16, 15, stepBadge, 8, 2);

  var padL = 62, padR = 22, padT = 58, padB = 40;
  var plotW = w - padL - padR, plotH = h - padT - padB;
  c.fillRect(padL, padT, plotW, plotH, 1);
  c.strokeRect(padL, padT, plotW, plotH, 3, 1);

  var rawVals = [], emaVals = [], valVals = [], allVals = [];
  for (var i = 0; i < hist.length; i++) {
    var rv = Number(hist[i].loss || 0);
    var ev = Number(hist[i].ema_loss || rv);
    var vv = Number(hist[i].val_loss || ev);
    rawVals.push(rv); emaVals.push(ev); valVals.push(vv);
    if (rv > 0) allVals.push(rv);
    if (ev > 0) allVals.push(ev);
    if (vv > 0) allVals.push(vv);
  }
  var yMin = allVals.length ? Math.max(0, Math.min.apply(null, allVals) * 0.90) : 0;
  var yMax = allVals.length ? Math.max(0.8, Math.min(5.2, Math.max.apply(null, allVals) * 1.06)) : 4.6;
  if (yMax - yMin < 0.35) yMax = yMin + 0.35;

  function toXY(idx, val) {
    var x = padL + (idx / Math.max(1, hist.length - 1)) * plotW;
    var norm = Math.max(0, Math.min(1, (val - yMin) / (yMax - yMin)));
    var y = padT + plotH - norm * plotH;
    return [x, y];
  }

  for (var t = 0; t < 5; t++) {
    var frac = t / 4.0;
    var yv = yMin + (yMax - yMin) * frac;
    var yy = Math.floor(padT + plotH - frac * plotH);
    c.drawDashedH(padL + 1, padL + plotW - 1, yy, 2, 5);
    var lbl = yv.toFixed(2);
    c.drawText(padL - c.textWidth(lbl, 1) - 8, yy - 3, lbl, 5, 1);
  }

  if (yMin <= 4.585 && 4.585 <= yMax) {
    var bxy = toXY(0, 4.585);
    c.drawDashedH(padL + 1, padL + plotW - 1, Math.floor(bxy[1]), 14, 4);
    c.drawText(padL + 6, Math.floor(bxy[1]) - 9, "RANDOM 4.585", 14, 1);
  }

  for (var i = 0; i < hist.length - 1; i++) {
    var a0 = toXY(i, rawVals[i]), a1 = toXY(i + 1, rawVals[i + 1]);
    c.drawLine(a0[0], a0[1], a1[0], a1[1], 4, 1.2);
  }
  for (var i = 0; i < hist.length - 1; i++) {
    var b0 = toXY(i, valVals[i]), b1 = toXY(i + 1, valVals[i + 1]);
    c.drawLine(b0[0], b0[1], b1[0], b1[1], 9, 2.0);
  }
  for (var i = 0; i < hist.length - 1; i++) {
    var c0 = toXY(i, emaVals[i]), c1 = toXY(i + 1, emaVals[i + 1]);
    c.drawLine(c0[0], c0[1], c1[0], c1[1], 8, 2.5);
  }

  var el = toXY(hist.length - 1, emaVals[emaVals.length - 1]);
  c.drawCircle(el[0], el[1], 4, 8);
  var vl = toXY(hist.length - 1, valVals[valVals.length - 1]);
  c.drawCircle(vl[0], vl[1], 3.5, 9);

  c.drawText(padL, h - 24, "STEP " + _fmtInt(hist[0].step || 0), 5, 1);
  c.drawText(padL + Math.floor(plotW / 2) - 42, h - 24, "BENCH LOSS: " + Number(bm.bench_loss || 0).toFixed(3), 10, 1);
  var endLbl = "STEP " + _fmtInt(hist[hist.length - 1].step || 0);
  c.drawText(padL + plotW - c.textWidth(endLbl, 1), h - 24, endLbl, 5, 1);

  var lx = padL + plotW - 216, ly = padT + 8;
  c.fillRect(lx - 8, ly - 4, 218, 42, 0);
  c.fillRect(lx, ly + 2, 14, 3, 8);
  c.drawText(lx + 20, ly, "EMA LOSS " + emaVals[emaVals.length - 1].toFixed(3), 6, 1);
  c.fillRect(lx, ly + 14, 14, 3, 9);
  c.drawText(lx + 20, ly + 12, "VAL LOSS " + valVals[valVals.length - 1].toFixed(3), 6, 1);
  c.fillRect(lx, ly + 26, 14, 2, 4);
  c.drawText(lx + 20, ly + 24, "RAW BATCH LOSS", 5, 1);

  return c.toPngBase64();
}

function renderDomainBarsPngBytes(snap) {
  var w = 760, h = 236;
  var c = new PixelCanvas(w, h, 0);
  c.strokeRect(0, 0, w, h, 2, 2);
  var st = snap.state || {};
  var bm = (snap.benchmark || st.fixed_benchmark || {}).latest || {};
  var domains = bm.domains || [];
  var initLoss = Number(st.initial_loss || 4.585) || 4.585;

  c.fillRect(2, 2, w - 4, 40, 1);
  c.drawText(16, 15, "DOMAIN MASTERY & BENCHMARK BREAKDOWN (0-100%)", 7, 2);

  c.fillRect(w - 280, 50, 12, 10, 11);
  c.drawText(w - 262, 52, "ACC %", 6, 1);
  c.fillRect(w - 180, 50, 12, 10, 12);
  c.drawText(w - 162, 52, "LOSS CUT %", 6, 1);

  if (!domains.length) {
    c.drawText(24, 110, "BENCHMARK DOMAIN STATS PENDING EVALUATION", 5, 2);
    return c.toPngSignedBytes();
  }

  var barX = 175, barMaxW = 435, rowY = 72;
  var ticks = [0, 25, 50, 75, 100];
  for (var ti = 0; ti < ticks.length; ti++) {
    var pt = ticks[ti];
    var tx = barX + Math.floor(barMaxW * pt / 100.0);
    for (var yy = rowY - 4; yy < rowY + 154; yy += 6) c.fillRect(tx, yy, 1, 3, 2);
    var tlbl = pt + "%";
    c.drawText(tx - Math.floor(c.textWidth(tlbl, 1) / 2), rowY + 156, tlbl, 5, 1);
  }

  for (var d = 0; d < Math.min(4, domains.length); d++) {
    var dom = domains[d];
    var name = String(dom.domain || "Domain").slice(0, 14);
    var acc = _clampPct(dom.acc);
    var lossVal = Number(dom.loss || initLoss);
    var lossCut = _clampPct(((initLoss - lossVal) / initLoss) * 100.0);

    c.drawText(18, rowY + 8, name, 6, 2);
    c.fillRect(barX, rowY + 2, barMaxW, 12, 2);
    c.fillRect(barX, rowY + 2, Math.max(2, Math.floor(barMaxW * acc / 100.0)), 12, 11);
    c.drawText(barX + barMaxW + 12, rowY + 4, "ACC " + acc.toFixed(1) + "%", 10, 1);

    c.fillRect(barX, rowY + 18, barMaxW, 12, 2);
    c.fillRect(barX, rowY + 18, Math.max(2, Math.floor(barMaxW * lossCut / 100.0)), 12, 12);
    c.drawText(barX + barMaxW + 12, rowY + 20, "CUT " + lossCut.toFixed(1) + "% (L=" + lossVal.toFixed(2) + ")", 13, 1);
    rowY += 39;
  }

  return c.toPngBase64();
}

function renderPipelineDiagramPngBytes(snap, pcts, isOffline, ageMin) {
  var w = 760, h = 235;
  var c = new PixelCanvas(w, h, 0);
  c.strokeRect(0, 0, w, h, 2, 2);
  var st = snap.state || {};
  var ar = snap.archive || {};
  var bm = (snap.benchmark || st.fixed_benchmark || {}).latest || {};
  var crawler = st.crawler || {};
  var rb = (snap.robots || {}).stats || (crawler.robots_stats || {}).stats || {};

  c.fillRect(2, 2, w - 4, 40, 1);
  c.drawText(16, 15, "WEBNET V2 ARCHITECTURE & CLOUD FAILOVER", 7, 2);
  var statusTxt = isOffline ? "STATUS: OFFLINE" : "STATUS: LIVE";
  c.drawText(w - c.textWidth(statusTxt, 2) - 16, 15, statusTxt, isOffline ? 14 : 10, 2);

  function drawNode(x, y, nw, nh, accent, t1, t2, t3) {
    c.fillRect(x, y, nw, nh, 1);
    c.strokeRect(x, y, nw, nh, accent, 2);
    c.fillRect(x, y, nw, 20, accent);
    c.drawText(x + 8, y + 6, t1, 0, 1);
    c.drawText(x + 8, y + 29, t2, 7, 1);
    c.drawText(x + 8, y + 44, t3, 5, 1);
  }
  function drawArrowR(x0, y, x1, col) {
    c.drawLine(x0, y, x1, y, col, 2);
    c.drawLine(x1 - 5, y - 4, x1, y, col, 2);
    c.drawLine(x1 - 5, y + 4, x1, y, col, 2);
  }

  var seedN = Number(st.seed_pool_count || 200);
  var yTop = 56, nw = 162, nh = 66;
  drawNode(18, yTop, nw, nh, 8, "1. LIVE INGEST", "8 APIS + " + seedN + " SEEDS", "QUEUE: " + Number(rb.frontier_size || 0));
  drawArrowR(182, yTop + 33, 204, 4);
  drawNode(206, yTop, nw, nh, 10, "2. ROBOTS + SSRF", "ALLOW: " + Number(rb.robots_allowed || 0), "SQLITE: " + Number(ar.total_docs || 0) + " DOCS");
  drawArrowR(370, yTop + 33, 392, 4);
  drawNode(394, yTop, nw, nh, 15, "3. INTERNETNETV2", "STEP " + _fmtInt(st.step || 0), "LOSS CUT: " + pcts.lossCut + "%");
  drawArrowR(558, yTop + 33, 580, 4);
  drawNode(582, yTop, nw, nh, 9, "4. 16-DOC BENCH", "ACC: " + Number(bm.bench_acc || 0).toFixed(1) + "%", "BPB: " + Number(bm.bench_bpb || 0).toFixed(3));

  c.drawLine(475, yTop + nh, 475, 136, 4, 2);
  c.drawLine(129, 136, 629, 136, 4, 2);
  var taps = [129, 379, 629];
  for (var ti = 0; ti < taps.length; ti++) {
    var tx = taps[ti];
    c.drawLine(tx, 136, tx, 150, 4, 2);
    c.drawLine(tx - 4, 146, tx, 150, 4, 2);
    c.drawLine(tx + 4, 146, tx, 150, 4, 2);
  }

  var yBot = 152, bw = 222, bh = 66;
  if (isOffline) {
    var ageLbl = ageMin !== null ? ("LAST SEEN: " + Math.round(ageMin) + "M AGO") : "NO RECENT PING";
    drawNode(18, yBot, bw, bh, 4, "LAPTOP SHUT DOWN", ageLbl, "TOKEN GOAL: " + pcts.tokenPct + "%");
  } else {
    drawNode(18, yBot, bw, bh, 8, "LAPTOP AWAKE (WIN)", "5M HEARTBEAT + 30M SMTP", "TOKEN GOAL: " + pcts.tokenPct + "%");
  }
  drawArrowR(242, yBot + 33, 266, 8);
  drawNode(268, yBot, bw, bh, 5, "SECRET GITHUB GIST", "REAL-TIME TELEMETRY SYNC", "SHARED STATE + CHARTS");
  drawArrowR(492, yBot + 33, 516, 14);
  drawNode(518, yBot, bw, bh, 14, isOffline ? "ACTIVE CLOUD SENDER" : "CLOUD FAILOVER READY",
    "APPS SCRIPT + GH ACTIONS", "FULL CHARTS + LAST STEP");

  return c.toPngBase64();
}

function installCloudTrigger() {
  var triggers = ScriptApp.getProjectTriggers();
  for (var i = 0; i < triggers.length; i++) {
    if (triggers[i].getHandlerFunction() === "checkWebNetAndEmail") {
      ScriptApp.deleteTrigger(triggers[i]);
    }
  }
  ScriptApp.newTrigger("checkWebNetAndEmail").timeBased().everyMinutes(15).create();
}

function testCloudEmailNow() {
  checkWebNetAndEmail(true);
}

function _fetchGistState(gistId, ghToken) {
  var url = "https://api.github.com/gists/" + gistId;
  var resp = UrlFetchApp.fetch(url, {
    method: "get",
    headers: {
      Authorization: "Bearer " + ghToken,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28"
    }
  });
  var gist = JSON.parse(resp.getContentText());
  var rawContent = (gist.files && gist.files[GIST_FILENAME] && gist.files[GIST_FILENAME].content) || "{}";
  return JSON.parse(rawContent);
}

function _patchGistState(gistId, ghToken, stateDoc) {
  var url = "https://api.github.com/gists/" + gistId;
  var patchPayload = { files: {} };
  patchPayload.files[GIST_FILENAME] = { content: JSON.stringify(stateDoc, null, 2) };
  UrlFetchApp.fetch(url, {
    method: "patch",
    contentType: "application/json",
    headers: {
      Authorization: "Bearer " + ghToken,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28"
    },
    payload: JSON.stringify(patchPayload)
  });
}

function _tryDispatchGitHubWorkflow(dispatchToken, forceSend) {
  if (!dispatchToken) return false;
  try {
    var apiUrl = "https://api.github.com/repos/" + GITHUB_REPO + "/actions/workflows/" + GITHUB_WORKFLOW + "/dispatches";
    var resp = UrlFetchApp.fetch(apiUrl, {
      method: "post",
      contentType: "application/json",
      muteHttpExceptions: true,
      headers: {
        Authorization: "Bearer " + dispatchToken,
        Accept: "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28"
      },
      payload: JSON.stringify({
        ref: "main",
        inputs: { force_send: forceSend ? "true" : "false" }
      })
    });
    return resp.getResponseCode() >= 200 && resp.getResponseCode() < 300;
  } catch (err) {
    return false;
  }
}

function _esc(val) {
  return String(val === undefined || val === null ? "" : val)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function _fmtNum(val, dec) {
  if (val === undefined || val === null || val === "") return "N/A";
  var n = Number(val);
  if (isNaN(n)) return _esc(val);
  var d = dec ? Number(dec) : 0;
  var parts = (d > 0 ? n.toFixed(d) : String(Math.round(n))).split(".");
  parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  return parts.join(".");
}

function _fmtInt(val) {
  return _fmtNum(val, 0);
}

function _clampPct(v) {
  var n = Number(v || 0);
  if (isNaN(n)) return 0;
  return Math.max(0, Math.min(100, n));
}

function _kpiCard(label, mainVal, subVal, borderColor, accentColor) {
  return (
    "<td style='width:24%;background:#f8fafc;border:1px solid #cbd5e1;" +
    "border-top:4px solid " + borderColor + ";border-radius:6px;padding:10px 8px;vertical-align:top;'>" +
    "<div style='font-size:10.5px;text-transform:uppercase;letter-spacing:0.6px;color:#64748b;font-weight:700;'>" + _esc(label) + "</div>" +
    "<div style='font-size:18px;font-weight:700;color:" + accentColor + ";margin:4px 0 2px 0;'>" + _esc(mainVal) + "</div>" +
    "<div style='font-size:11px;color:#475569;'>" + _esc(subVal) + "</div></td>"
  );
}

function _barRow(label, pct, detail, color) {
  var safePct = _clampPct(pct).toFixed(1);
  return (
    "<tr>" +
    "<td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;width:30%;'>" + _esc(label) + "</td>" +
    "<td style='padding:7px 10px;border:1px solid #cbd5e1;'>" +
    "<div style='background:#e2e8f0;border-radius:999px;height:12px;width:100%;overflow:hidden;'>" +
    "<div style='background:" + color + ";height:12px;width:" + safePct + "%;border-radius:999px;'></div></div>" +
    "<div style='margin-top:4px;font-size:11.5px;color:#475569;'><strong style='color:#0f172a;'>" + safePct + "%</strong> &mdash; " + _esc(detail) + "</div>" +
    "</td></tr>"
  );
}

function _flowBox(title, sub, bg, border, titleColor) {
  return (
    "<td style='background:" + bg + ";border:1px solid " + border + ";border-radius:6px;padding:8px 6px;text-align:center;vertical-align:top;width:17%;'>" +
    "<div style='font-size:11.5px;font-weight:700;color:" + (titleColor || "#0f172a") + ";'>" + _esc(title) + "</div>" +
    "<div style='font-size:10.5px;color:#334155;margin-top:3px;'>" + _esc(sub) + "</div></td>"
  );
}

function _arrowCell() {
  return "<td style='text-align:center;vertical-align:middle;font-size:15px;font-weight:700;color:#64748b;padding:0 2px;'>&rarr;</td>";
}

function buildFullCloudReportData(stateDoc, nowSec) {
  var lastHbSec = Number(stateDoc.last_heartbeat_utc || 0);
  var hbAgeMin = lastHbSec > 0 ? (nowSec - lastHbSec) / 60.0 : 9999.0;
  var hbAgeRound = Math.round(hbAgeMin);
  var snap = stateDoc.snapshot || {};
  var st = snap.state || {};
  var ar = snap.archive || {};
  var bm = (snap.benchmark || st.fixed_benchmark || {}).latest || {};
  var reg = st.regression_alert || bm.regression || {};
  var crawler = st.crawler || {};
  var rb = (snap.robots || {}).stats || (crawler.robots_stats || {}).stats || {};
  var ckpt = st.checkpoint || {};
  var valMetrics = st.val_metrics || {};
  var lora = st.lora || {};
  var bpe = st.bpe_experiment || {};
  var cbLatest = (st.code_benchmark || {}).latest || null;
  var gemini = st.gemini || {};
  var grok = st.grok || {};
  var boosts = st.domain_boosts || {};

  var step = st.step !== undefined ? st.step : "Unknown";
  var initLoss = Number(st.initial_loss || 4.585) || 4.585;
  var emaLoss = Number(st.ema_loss || initLoss);
  var valLoss = Number(st.val_loss || initLoss);
  var benchLoss = Number(bm.bench_loss || initLoss);

  var tokensSeen = Math.max(0, Number(st.tokens_seen || 0));
  var milestone = 100000000;
  while (tokensSeen >= milestone) milestone += 100000000;
  var milestoneM = Math.round(milestone / 1e6);
  var tokensM = tokensSeen / 1e6;

  var accepted = Number(crawler.total_pages || 0);
  var rejQ = Number(crawler.rejected_quality || 0);
  var rejD = Number(crawler.rejected_dup || 0);
  var totalSeen = accepted + rejQ + rejD;
  var pagesInRun = Number(rb.pages_in_run || 0);
  var maxPagesRun = Math.max(1, Number(rb.max_pages_per_run || 1000));

  var pcts = {
    tokenPct: _clampPct((tokensSeen / milestone) * 100.0).toFixed(1),
    lossCut: _clampPct(((initLoss - emaLoss) / initLoss) * 100.0).toFixed(1),
    valCut: _clampPct(((initLoss - valLoss) / initLoss) * 100.0).toFixed(1),
    emaAcc: _clampPct(st.ema_acc || 0).toFixed(1),
    valAcc: _clampPct(valMetrics.val_acc || 0).toFixed(1),
    benchAcc: _clampPct(bm.bench_acc || 0).toFixed(1),
    yieldPct: (totalSeen > 0 ? _clampPct((accepted / totalSeen) * 100.0) : 0).toFixed(1),
    runPct: _clampPct((pagesInRun / maxPagesRun) * 100.0).toFixed(1)
  };
  pcts.mastery = ((Number(pcts.lossCut) + Number(pcts.valCut) + Number(pcts.emaAcc) + Number(pcts.benchAcc)) / 4.0).toFixed(1);

  var isOffline = !snap.online || hbAgeMin >= STALE_MINUTES;
  var subject = isOffline
    ? "WebNet v2 Offline Alert - Laptop Closed (Last Step " + step + ")"
    : "WebNet v2 Cloud Progress Report - Step " + step;

  var plainBody =
    "WebNet v2 Google Cloud Monitor (" + new Date(nowSec * 1000).toUTCString() + ")\n" +
    "Status: " + (isOffline ? "OFFLINE (Laptop shut down / sleeping)" : "ONLINE") + "\n" +
    "Last Heartbeat: " + (stateDoc.last_heartbeat_iso || "Unknown") + " (" + hbAgeRound + " min ago)\n" +
    "Step: " + _fmtInt(step) + " | Tokens Seen: " + _fmtInt(tokensSeen) + " (" + pcts.tokenPct + "% of " + milestoneM + "M)\n" +
    "Overall Mastery: " + pcts.mastery + "% | EMA Loss: " + emaLoss.toFixed(4) + " | Val Loss: " + valLoss.toFixed(4) + "\n" +
    "Fixed Benchmark: " + benchLoss.toFixed(4) + " loss | " + _fmtNum(bm.bench_bpb, 3) + " bpb | " + pcts.benchAcc + "% acc\n" +
    "Archive: " + _fmtInt(ar.total_docs) + " docs | " + _fmtInt(ar.total_chars) + " chars | Avg Q=" + _fmtNum(ar.avg_quality, 3) + "\n";

  var kpiStrip =
    "<table style='width:100%;border-collapse:separate;border-spacing:6px 0;margin:0 -6px 18px -6px;'><tr>" +
    _kpiCard("Milestone (" + milestoneM + "M)", pcts.tokenPct + "%", "Step " + _fmtInt(step) + " (" + tokensM.toFixed(1) + "M tok)", "#2563eb", "#1d4ed8") +
    _kpiCard("Loss Learned", pcts.lossCut + "%", "EMA " + emaLoss.toFixed(3) + " | Acc " + pcts.emaAcc + "%", "#7c3aed", "#6d28d9") +
    _kpiCard("16-Doc Bench", pcts.benchAcc + "%", "Loss " + benchLoss.toFixed(3) + " | " + _fmtNum(bm.bench_bpb, 2) + " BPB", "#059669", "#047857") +
    _kpiCard("Knowledge DB", _fmtInt(ar.total_docs), _fmtInt(ar.total_chars) + " ch | Q=" + _fmtNum(ar.avg_quality, 3), "#d97706", "#b45309") +
    "</tr></table>";

  var chartsGallery =
    "<h2 style='margin:18px 0 10px 0;font-size:15.5px;color:#0f172a;border-bottom:2px solid #e2e8f0;padding-bottom:5px;'>" +
    "1. Live Neural Observatory Visual Charts &amp; Diagrams</h2>" +
    "<div style='margin-bottom:12px;border-radius:8px;overflow:hidden;border:1px solid #334155;'>" +
    "<img src='cid:loss_chart' alt='Training Loss Trajectory' style='display:block;width:100%;max-width:708px;height:auto;'></div>" +
    "<div style='margin-bottom:12px;border-radius:8px;overflow:hidden;border:1px solid #334155;'>" +
    "<img src='cid:domain_chart' alt='Domain Mastery Breakdown' style='display:block;width:100%;max-width:708px;height:auto;'></div>" +
    "<div style='margin-bottom:18px;border-radius:8px;overflow:hidden;border:1px solid #334155;'>" +
    "<img src='cid:pipeline_diagram' alt='Architecture and Cloud Failover' style='display:block;width:100%;max-width:708px;height:auto;'></div>";

  var pctSection =
    "<h2 style='margin:0 0 10px 0;font-size:15.5px;color:#0f172a;border-bottom:2px solid #e2e8f0;padding-bottom:5px;'>" +
    "2. Neural Network Mastery Breakdown (100% Scale)</h2>" +
    "<table style='width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:18px;'><tbody>" +
    _barRow("Overall Neural Mastery (0-100%)", pcts.mastery, "Composite avg of Entropy Cut (" + pcts.lossCut + "% / " + pcts.valCut + "%) & Acc (" + pcts.emaAcc + "% / " + pcts.benchAcc + "%)", "#0f172a") +
    _barRow("Token Milestone (" + milestoneM + "M)", pcts.tokenPct, tokensM.toFixed(2) + "M / " + milestoneM + ".00M tokens processed", "#2563eb") +
    _barRow("Train Entropy Reduction", pcts.lossCut, "Reduced cross-entropy from " + initLoss.toFixed(3) + " -> " + emaLoss.toFixed(4), "#7c3aed") +
    _barRow("Validation Entropy Cut", pcts.valCut, "Held-out val loss " + valLoss.toFixed(4) + " vs random " + initLoss.toFixed(3), "#0284c7") +
    _barRow("Next-Char Train Accuracy", pcts.emaAcc, "EMA next-character prediction accuracy (out of 100%)", "#059669") +
    _barRow("Held-Out Val Accuracy", pcts.valAcc, "Unseen rolling val tails (" + _fmtInt(valMetrics.val_docs) + " docs)", "#0d9488") +
    _barRow("Locked 16-Doc Bench Acc", pcts.benchAcc, "Bench Loss " + benchLoss.toFixed(4) + " (" + (reg.message || "N/A") + ")", "#d97706") +
    _barRow("Corpus Quality Yield", pcts.yieldPct, _fmtInt(accepted) + " accepted vs " + _fmtInt(rejQ) + " qual + " + _fmtInt(rejD) + " dup", "#16a34a") +
    _barRow("Open-Web Crawl Run Quota", pcts.runPct, _fmtInt(pagesInRun) + " / " + _fmtInt(maxPagesRun) + " pages in run", "#4f46e5") +
    "</tbody></table>";

  var seedN = Number(st.seed_pool_count || 200);
  var regMsg = reg.active ? "Alert" : "Healthy";
  var flowchartsHtml =
    "<h2 style='margin:20px 0 8px 0;font-size:15.5px;color:#0f172a;border-bottom:2px solid #e2e8f0;padding-bottom:5px;'>" +
    "3. Live Architecture &amp; Training Flowcharts</h2>" +
    "<p style='margin:0 0 8px 0;font-size:12px;color:#475569;'><strong>Pipeline Flow:</strong> Ingestion &rarr; Security &rarr; Archive &rarr; Autograd &rarr; Benchmark</p>" +
    "<table style='width:100%;border-collapse:separate;border-spacing:0 6px;margin-bottom:14px;'><tr>" +
    _flowBox("1. Live Feeds", "8 APIs + " + seedN + " Seeds", "#eff6ff", "#93c5fd", "#1d4ed8") + _arrowCell() +
    _flowBox("2. Robots & SSRF", "Allow:" + _fmtInt(rb.robots_allowed || 0) + " | Q:" + _fmtInt(rb.frontier_size || 0), "#f0fdf4", "#86efac", "#15803d") + _arrowCell() +
    _flowBox("3. SQLite + Corpus", _fmtInt(ar.total_docs || 0) + " Docs Stored", "#fefce8", "#fde047", "#a16207") + _arrowCell() +
    _flowBox("4. InternetNetV2", "Step " + _fmtInt(step) + " | " + emaLoss.toFixed(4), "#faf5ff", "#d8b4fe", "#7e22ce") + _arrowCell() +
    _flowBox("5. 16-Doc Bench", pcts.benchAcc + "% (" + regMsg + ")", "#fff1f2", "#fda4af", "#be123c") +
    "</tr></table>" +
    "<p style='margin:6px 0 8px 0;font-size:12px;color:#475569;'><strong>Execution Loop:</strong> 4-Phase PyTorch Step &amp; Always-On Cloud Reporting</p>" +
    "<table style='width:100%;border-collapse:separate;border-spacing:0 6px;margin-bottom:18px;'><tr>" +
    _flowBox("Phase 1: Forward", "RoPE + 10L SwiGLU", "#f8fafc", "#cbd5e1") + _arrowCell() +
    _flowBox("Phase 2: Loss", "CE + Z-Loss (" + pcts.lossCut + "% cut)", "#f8fafc", "#cbd5e1") + _arrowCell() +
    _flowBox("Phase 3: Backward", "Grad " + _fmtNum(st.ema_grad_norm, 3), "#f8fafc", "#cbd5e1") + _arrowCell() +
    _flowBox("Phase 4: AdamW", "Clip 1.25 + EMA", "#f8fafc", "#cbd5e1") + _arrowCell() +
    _flowBox("Cloud Failover", "Win 5m <-> Google/GH", "#ecfeff", "#67e8f9", "#0e7490") +
    "</tr></table>";

  var internalsTable =
    "<h2 style='margin:20px 0 10px 0;font-size:15.5px;color:#0f172a;border-bottom:2px solid #e2e8f0;padding-bottom:5px;'>" +
    "4. Model Internals, Optimizer &amp; AI Subsystems</h2>" +
    "<table style='width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:18px;'><tbody>" +
    "<tr style='background:#f8fafc;'><td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;width:34%;'>Architecture &amp; Runtime</td>" +
    "<td style='padding:7px 10px;border:1px solid #cbd5e1;'><code>" + _esc(st.arch || "96d · 4h · 10L · ctx768") + "</code> (" + _fmtInt(st.param_count || 1117344) + " params) &bull; Running: <strong>" + _esc(st.running) + "</strong> &bull; Speed: <code>" + _esc(st.speed_mode || "N/A") + "</code></td></tr>" +
    "<tr><td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;'>Step &amp; Checkpoints</td>" +
    "<td style='padding:7px 10px;border:1px solid #cbd5e1;'>Step <strong>" + _fmtInt(step) + "</strong> &bull; Tokens: <strong>" + _fmtInt(tokensSeen) + "</strong> &bull; Saved Step: <strong>" + _fmtInt(ckpt.last_saved_step) + "</strong> &bull; Best Val: <strong>" + _fmtNum(st.best_val_loss, 4) + "</strong></td></tr>" +
    "<tr style='background:#f8fafc;'><td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;'>Optimizer &amp; Gradients</td>" +
    "<td style='padding:7px 10px;border:1px solid #cbd5e1;'>LR: <strong>" + _fmtNum(st.lr, 6) + "</strong> (" + _fmtNum(st.lr_scale, 2) + "x) &bull; Raw/EMA Grad: <strong>" + _fmtNum(st.grad_norm_raw, 3) + " / " + _fmtNum(st.ema_grad_norm, 3) + "</strong> &bull; Clip: <strong>" + _fmtNum(st.clip_rate, 1) + "%</strong></td></tr>" +
    "<tr><td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;'>Logits &amp; Generalization</td>" +
    "<td style='padding:7px 10px;border:1px solid #cbd5e1;'>Z-Loss: <strong>" + _fmtNum(st.z_loss, 5) + "</strong> &bull; Max |Logit|: <strong>" + _fmtNum(st.max_logit, 2) + "</strong> &bull; BPC/PPL: <strong>" + _fmtNum(st.bpc, 3) + " / " + _fmtNum(st.perplexity, 2) + "</strong></td></tr>" +
    "<tr style='background:#f8fafc;'><td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;'>AI Bridges &amp; Labs</td>" +
    "<td style='padding:7px 10px;border:1px solid #cbd5e1;'>LoRA: <code>" + _esc(lora.status || "idle") + "</code> (step " + _fmtInt(lora.step || 0) + ") &bull; BPE (" + _fmtInt(bpe.vocab_size || 4096) + "): <code>" + _esc(bpe.status || "idle") + "</code> (step " + _fmtInt(bpe.step || 0) + ") &bull; Gemini: <strong>" + (gemini.configured ? "Ready" : "Off") + "</strong> &bull; Grok Cycles: <strong>" + _fmtInt(grok.cycles_completed || 0) + "</strong>" + (cbLatest ? (" &bull; Code Pass@1: <strong>" + _fmtNum(cbLatest.pass_at_1_pct, 1) + "%</strong> (Syntax " + _fmtNum(cbLatest.syntax_ok_pct, 0) + "%)") : "") + "</td></tr>" +
    "</tbody></table>";

  var domains = bm.domains || [];
  var domainRows = "";
  for (var d = 0; d < domains.length; d++) {
    var dom = domains[d];
    var bg = (d % 2) ? "background:#f8fafc;" : "";
    var accV = _clampPct(dom.acc).toFixed(1);
    var dv = dom.delta_vs_best;
    var deltaStr = (dv !== undefined && dv !== null) ? ((Number(dv) >= 0 ? "+" : "") + Number(dv).toFixed(4)) : "N/A";
    var boostVal = boosts[dom.domain];
    var boostStr = (boostVal !== undefined && boostVal !== null) ? (Number(boostVal).toFixed(2) + "x") : "1.00x";
    var accBar =
      "<div style='background:#e2e8f0;border-radius:999px;height:8px;width:72px;display:inline-block;vertical-align:middle;margin-right:6px;overflow:hidden;'>" +
      "<div style='background:#2563eb;height:8px;width:" + accV + "%;'></div></div>" + accV + "%";
    domainRows +=
      "<tr style='" + bg + "'><td style='padding:6px 8px;border:1px solid #cbd5e1;font-weight:600;'>" + _esc(dom.domain) + "</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + _fmtNum(dom.loss, 4) + "</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + _fmtNum(dom.bpb, 3) + "</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + _fmtNum(dom.ppl, 2) + "</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;white-space:nowrap;'>" + accBar + "</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + _esc(deltaStr) + "</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + _esc(boostStr) + "</td></tr>";
  }

  var valDoms = valMetrics.domains || [];
  var valRows = "";
  for (var v = 0; v < valDoms.length; v++) {
    var vd = valDoms[v];
    var vbg = (v % 2) ? "background:#f8fafc;" : "";
    valRows +=
      "<tr style='" + vbg + "'><td style='padding:6px 8px;border:1px solid #cbd5e1;font-weight:600;'>" + _esc(vd.domain) + "</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + _fmtInt(vd.docs) + "</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + _fmtNum(vd.loss, 3) + "</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + _fmtNum(vd.bpc, 3) + "</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + _fmtNum(vd.ppl, 1) + "</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + _fmtNum(vd.acc, 1) + "%</td></tr>";
  }

  var evalSection =
    "<h2 style='margin:20px 0 10px 0;font-size:15.5px;color:#0f172a;border-bottom:2px solid #e2e8f0;padding-bottom:5px;'>" +
    "5. Dual Evaluation: Fixed 16-Passage Benchmark &amp; Rolling Val</h2>" +
    (domainRows
      ? "<table style='width:100%;border-collapse:collapse;font-size:12px;margin-bottom:14px;'><thead><tr style='background:#1e293b;color:#fff;'>" +
        "<th style='padding:7px 8px;border:1px solid #334155;text-align:left;'>Domain</th><th style='padding:7px 8px;border:1px solid #334155;text-align:right;'>Loss</th>" +
        "<th style='padding:7px 8px;border:1px solid #334155;text-align:right;'>BPB</th><th style='padding:7px 8px;border:1px solid #334155;text-align:right;'>PPL</th>" +
        "<th style='padding:7px 8px;border:1px solid #334155;text-align:left;'>Acc (100%)</th><th style='padding:7px 8px;border:1px solid #334155;text-align:right;'>Delta</th>" +
        "<th style='padding:7px 8px;border:1px solid #334155;text-align:right;'>Boost</th></tr></thead><tbody>" + domainRows + "</tbody></table>"
      : "") +
    (valRows
      ? "<p style='margin:0 0 6px 0;font-size:12px;font-weight:600;color:#334155;'>Rolling Held-Out Validation Breakdown</p>" +
        "<table style='width:100%;border-collapse:collapse;font-size:12px;margin-bottom:18px;'><thead><tr style='background:#334155;color:#fff;'>" +
        "<th style='padding:6px 8px;border:1px solid #475569;text-align:left;'>Domain</th><th style='padding:6px 8px;border:1px solid #475569;text-align:right;'>Docs</th>" +
        "<th style='padding:6px 8px;border:1px solid #475569;text-align:right;'>Loss</th><th style='padding:6px 8px;border:1px solid #475569;text-align:right;'>BPC</th>" +
        "<th style='padding:6px 8px;border:1px solid #475569;text-align:right;'>PPL</th><th style='padding:6px 8px;border:1px solid #475569;text-align:right;'>Acc</th></tr></thead><tbody>" +
        valRows + "</tbody></table>"
      : "");

  var bySrc = ar.by_source || [];
  var denom = Math.max(1, Number(ar.total_docs || 0));
  var srcRows = "";
  for (var s = 0; s < Math.min(11, bySrc.length); s++) {
    var item = bySrc[s];
    var share = _clampPct((Number(item.count || 0) / denom) * 100.0).toFixed(1);
    srcRows +=
      "<tr><td style='padding:5px 8px;border:1px solid #cbd5e1;font-weight:600;width:22%;'>" + _esc(item.source || "unknown") + "</td>" +
      "<td style='padding:5px 8px;border:1px solid #cbd5e1;width:46%;'><div style='background:#e2e8f0;border-radius:999px;height:10px;width:100%;overflow:hidden;'>" +
      "<div style='background:#0f766e;height:10px;width:" + share + "%;border-radius:999px;'></div></div></td>" +
      "<td style='padding:5px 8px;border:1px solid #cbd5e1;text-align:right;font-size:12px;'><strong>" + _fmtInt(item.count) + "</strong> (" + share + "%) &bull; " + _fmtInt(item.chars) + " ch</td></tr>";
  }

  var recentDocs = (crawler.docs || []).slice(0, 5);
  var docsHtml = "";
  if (recentDocs.length) {
    var dr = "";
    for (var rd = 0; rd < recentDocs.length; rd++) {
      var doc = recentDocs[rd];
      var dbg = (rd % 2) ? "background:#f8fafc;" : "";
      var ttl = _esc(String(doc.title || "Untitled").slice(0, 70));
      var link = doc.url ? "<a href='" + _esc(doc.url) + "' style='color:#2563eb;text-decoration:none;'>" + ttl + "</a>" : ttl;
      dr += "<tr style='" + dbg + "'><td style='padding:6px 8px;border:1px solid #cbd5e1;'>" + link + "</td>" +
        "<td style='padding:6px 8px;border:1px solid #cbd5e1;'><code>" + _esc(doc.source || "web") + "</code></td>" +
        "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + _fmtInt(doc.chars) + "</td>" +
        "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + _fmtNum(doc.quality, 2) + "</td></tr>";
    }
    docsHtml =
      "<p style='margin:14px 0 6px 0;font-size:12px;font-weight:600;color:#334155;'>Latest Ingested Knowledge Documents</p>" +
      "<table style='width:100%;border-collapse:collapse;font-size:12px;margin-bottom:14px;'><thead><tr style='background:#334155;color:#fff;'>" +
      "<th style='padding:6px 8px;border:1px solid #475569;text-align:left;'>Title &amp; Source Link</th><th style='padding:6px 8px;border:1px solid #475569;text-align:left;'>Feed</th>" +
      "<th style='padding:6px 8px;border:1px solid #475569;text-align:right;'>Chars</th><th style='padding:6px 8px;border:1px solid #475569;text-align:right;'>Quality</th>" +
      "</tr></thead><tbody>" + dr + "</tbody></table>";
  }

  var recentEv = (crawler.events || []).slice(0, 6);
  var evHtml = "";
  if (recentEv.length) {
    var er = "";
    for (var re = 0; re < recentEv.length; re++) {
      var ev = recentEv[re];
      var ebg = (re % 2) ? "background:#f8fafc;" : "";
      var ok = ev.ok !== false;
      er += "<tr style='" + ebg + "'><td style='padding:5px 8px;border:1px solid #cbd5e1;white-space:nowrap;'>" +
        "<span style='background:" + (ok ? "#dcfce7" : "#fee2e2") + ";color:" + (ok ? "#166534" : "#991b1b") + ";padding:2px 6px;border-radius:4px;font-size:11px;font-weight:600;'>" + _esc(ev.status || "Event") + "</span></td>" +
        "<td style='padding:5px 8px;border:1px solid #cbd5e1;font-size:11.5px;'>" + _esc(String(ev.detail || "").slice(0, 95)) + "</td></tr>";
    }
    evHtml =
      "<p style='margin:10px 0 6px 0;font-size:12px;font-weight:600;color:#334155;'>Recent Live Crawler &amp; Rate-Limit Events</p>" +
      "<table style='width:100%;border-collapse:collapse;font-size:12px;margin-bottom:16px;'><tbody>" + er + "</tbody></table>";
  }

  var archiveSection =
    "<h2 style='margin:20px 0 10px 0;font-size:15.5px;color:#0f172a;border-bottom:2px solid #e2e8f0;padding-bottom:5px;'>" +
    "6. SQLite FTS5 Knowledge Archive &amp; WebNetBot Crawler</h2>" +
    "<table style='width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:12px;'><tbody>" +
    "<tr style='background:#f8fafc;'><td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;width:34%;'>SQLite FTS5 Archive</td>" +
    "<td style='padding:7px 10px;border:1px solid #cbd5e1;'><strong>" + _fmtInt(ar.total_docs) + "</strong> docs &bull; <strong>" + _fmtInt(ar.total_chars) + "</strong> chars &bull; Avg Quality: <strong>" + _fmtNum(ar.avg_quality, 3) + "</strong> &bull; DB Size: <strong>" + _fmtNum(ar.db_kb, 1) + " KB</strong></td></tr>" +
    "<tr><td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;'>Corpus Yield &amp; Dedup</td>" +
    "<td style='padding:7px 10px;border:1px solid #cbd5e1;'>Accepted: <strong>" + _fmtInt(accepted) + "</strong> (" + pcts.yieldPct + "%) &bull; Rejected Qual: <strong>" + _fmtInt(rejQ) + "</strong> &bull; Rejected Dup: <strong>" + _fmtInt(rejD) + "</strong></td></tr>" +
    "<tr style='background:#f8fafc;'><td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;'>Robots.txt Safeguards</td>" +
    "<td style='padding:7px 10px;border:1px solid #cbd5e1;'>Allowed: <strong>" + _fmtInt(rb.robots_allowed) + "</strong> &bull; Blocked: <strong>" + _fmtInt(rb.robots_blocked) + "</strong> &bull; Sitemaps Pending: <strong>" + _fmtInt(rb.pending_sitemaps) + "</strong> &bull; Frontier: <strong>" + _fmtInt(rb.frontier_size) + "</strong> &bull; 429/403: <strong>" + _fmtInt(rb.errors_429) + " / " + _fmtInt(rb.errors_403) + "</strong></td></tr>" +
    "</tbody></table>" +
    (srcRows ? "<p style='margin:0 0 6px 0;font-size:12px;font-weight:600;color:#334155;'>Archive Composition by Source (% of Stored Docs)</p><table style='width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:18px;'><tbody>" + srcRows + "</tbody></table>" : "") +
    docsHtml + evHtml;

  var headerBg = isOffline ? "#7f1d1d" : "#0f172a";
  var bannerHtml = isOffline
    ? "<div style='background:#fef2f2;border:1px solid #fca5a5;border-radius:6px;padding:12px 14px;margin-bottom:18px;font-size:13.5px;color:#7f1d1d;'>" +
      "<strong>Laptop / WebNet Offline:</strong> No heartbeat received from your Windows laptop for <strong>" + hbAgeRound + " minutes</strong> " +
      "(last seen: <code>" + _esc(stateDoc.last_heartbeat_iso || "Never") + "</code>). Below is the complete last recorded training telemetry &amp; charts.</div>"
    : "";

  var htmlBody =
    "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'></head>" +
    "<body style='margin:0;padding:0;background:#f4f6f9;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,Arial,sans-serif;color:#1e293b;line-height:1.55;'>" +
    "<div style='max-width:760px;margin:24px auto;background:#fff;border:1px solid #cbd5e1;border-radius:8px;overflow:hidden;'>" +
    "<div style='background:" + headerBg + ";color:#fff;padding:20px 26px;'>" +
    "<p style='margin:0 0 4px 0;font-size:12px;letter-spacing:1.1px;text-transform:uppercase;color:#cbd5e1;'>WebNet v2 Always-On Google Cloud Monitor</p>" +
    "<h1 style='margin:0;font-size:20px;font-weight:600;color:#fff;'>" + (isOffline ? "WebNet System Offline" : "Cloud Progress Report") + " &mdash; Step " + _fmtInt(step) + "</h1>" +
    "<p style='margin:6px 0 0 0;font-size:13px;color:#e2e8f0;'>Checked at " + _esc(new Date(nowSec * 1000).toUTCString()) + " &bull; Last heartbeat: " + _esc(stateDoc.last_heartbeat_iso || "Never") + "</p>" +
    "</div><div style='padding:22px 26px;'>" +
    bannerHtml + kpiStrip + chartsGallery + pctSection + flowchartsHtml + internalsTable + evalSection + archiveSection +
    "<p style='margin:18px 0 0 0;font-size:12px;color:#64748b;'>Sent automatically by Google Apps Script cloud monitor (runs 24/7 even when your laptop is shut down).</p>" +
    "</div></div></body></html>";

  var pngBase64 = {};
  if (snap.state) {
    try {
      pngBase64 = {
        loss_chart: renderLossChartPngBytes(snap),
        domain_chart: renderDomainBarsPngBytes(snap),
        pipeline_diagram: renderPipelineDiagramPngBytes(snap, pcts, isOffline, hbAgeMin)
      };
    } catch (chartErr) {
      Logger.log("PNG chart render warning: " + chartErr);
      pngBase64 = {};
    }
  }

  return { subject: subject, plainBody: plainBody, htmlBody: htmlBody, pngBase64: pngBase64 };
}

function checkWebNetAndEmail(forceSend) {
  var isForced = forceSend === true;
  var props = PropertiesService.getScriptProperties();
  var gistId = (props.getProperty("HEARTBEAT_GIST_ID") || "").trim();
  var ghToken = (props.getProperty("HEARTBEAT_GH_TOKEN") || "").trim();
  var dispatchToken = (props.getProperty("GITHUB_DISPATCH_TOKEN") || "").trim();
  var toEmail = (props.getProperty("REPORT_TO_EMAIL") || Session.getActiveUser().getEmail() || "").trim();
  if (!gistId || !ghToken) {
    throw new Error("Missing HEARTBEAT_GIST_ID or HEARTBEAT_GH_TOKEN in Script Properties.");
  }
  if (!toEmail) {
    throw new Error("Missing REPORT_TO_EMAIL in Script Properties.");
  }

  var stateDoc = _fetchGistState(gistId, ghToken);
  var nowSec = Date.now() / 1000.0;
  var lastEmailSec = Number(stateDoc.last_email_utc || 0);
  var emailAgeMin = lastEmailSec > 0 ? (nowSec - lastEmailSec) / 60.0 : 9999.0;
  if (!isForced && lastEmailSec > 0 && emailAgeMin < DEDUP_MINUTES) {
    Logger.log("Skipped duplicate: email already sent " + emailAgeMin.toFixed(1) + "m ago by " + (stateDoc.last_email_source || "unknown"));
    return;
  }

  // First try dispatching GitHub Actions if token provided (skips if GitHub Actions handles it)
  if (_tryDispatchGitHubWorkflow(dispatchToken, isForced)) {
    Utilities.sleep(30000);
    var refreshed = _fetchGistState(gistId, ghToken);
    if (Number(refreshed.last_email_utc || 0) > lastEmailSec) {
      Logger.log("GitHub Actions delivered email cleanly.");
      return;
    }
    stateDoc = refreshed;
  }

  var report = buildFullCloudReportData(stateDoc, nowSec);
  var inlineImages = {};
  var keys = Object.keys(report.pngBase64 || {});
  for (var k = 0; k < keys.length; k++) {
    var cid = keys[k];
    try {
      var rawBytes = Utilities.base64Decode(report.pngBase64[cid]);
      inlineImages[cid] = Utilities.newBlob(rawBytes, "image/png", cid + ".png");
    } catch (blobErr) {
      Logger.log("Blob decode failed for " + cid + ": " + blobErr);
    }
  }

  try {
    if (Object.keys(inlineImages).length > 0) {
      MailApp.sendEmail({
        to: toEmail,
        subject: report.subject,
        body: report.plainBody,
        htmlBody: report.htmlBody,
        inlineImages: inlineImages
      });
    } else {
      MailApp.sendEmail({
        to: toEmail,
        subject: report.subject,
        body: report.plainBody,
        htmlBody: report.htmlBody
      });
    }
  } catch (sendErr) {
    Logger.log("Inline image email failed (" + sendErr + "); retrying HTML without inline PNGs.");
    MailApp.sendEmail({
      to: toEmail,
      subject: report.subject,
      body: report.plainBody,
      htmlBody: report.htmlBody
    });
  }

  Logger.log("Sent email '" + report.subject + "' to " + toEmail + " (inline PNGs=" + Object.keys(inlineImages).length + ")");
  stateDoc.last_email_utc = nowSec;
  stateDoc.last_email_source = "google-apps-script";
  _patchGistState(gistId, ghToken, stateDoc);
}
