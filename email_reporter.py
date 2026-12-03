"""Standalone WebNet v2 progress reporter, Gmail SMTP mailer, and cloud heartbeat watcher.

Runs locally via Windows Task Scheduler (`--tick` every 10 min or `--once`) and in
GitHub Actions (`--cloud-check` every ~30 min) so progress and offline alerts keep
arriving even when the laptop is shut down.

Configuration via environment variables or `.env`:
    GMAIL_APP_PASSWORD (or SMTP_PASS) : 16-character Google App Password
    SMTP_USER / REPORT_FROM_EMAIL     : Sender Gmail address (default: i.rishisharma2007@gmail.com)
    REPORT_TO_EMAIL                   : Recipient address (default: i.rishisharma2007@gmail.com)
    SMTP_HOST / SMTP_PORT             : SMTP host/port (default: smtp.gmail.com:465)
    WEBNET_URL                        : Local WebNet server URL (default: http://127.0.0.1:8000)
    HEARTBEAT_GIST_ID                 : Secret GitHub Gist ID for telemetry sync
    HEARTBEAT_GH_TOKEN                : GitHub token with `gist` scope
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import html
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import smtplib
import ssl
import sys
import time
import urllib.error
import urllib.request

import png_charts

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
LOG_DIR = BASE_DIR / "logs"
STATE_PATH = LOG_DIR / "reporter_state.json"
DEFAULT_EMAIL = "i.rishisharma2007@gmail.com"
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
GIST_FILENAME = "webnet_telemetry.json"
LOCAL_EMAIL_INTERVAL_SEC = 28 * 60
CLOUD_DEDUP_SEC = 24 * 60
HEARTBEAT_STALE_SEC = 15 * 60


def setup_logger() -> logging.Logger:
    """Configure a rotating file logger under logs/email_reporter.log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("webnet.email_reporter")
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    handler = RotatingFileHandler(
        LOG_DIR / "email_reporter.log",
        maxBytes=1_000_000,
        backupCount=2,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    log.addHandler(handler)
    return log


def load_env_config(env_path: Path = ENV_PATH) -> dict[str, str]:
    """Load non-empty key/value pairs from `.env` overlaid by OS environment variables."""
    cfg: dict[str, str] = {}
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val:
                cfg[key] = val
    env_keys = (
        "GMAIL_APP_PASSWORD",
        "SMTP_PASS",
        "SMTP_USER",
        "REPORT_FROM_EMAIL",
        "REPORT_TO_EMAIL",
        "SMTP_HOST",
        "SMTP_PORT",
        "WEBNET_URL",
        "HEARTBEAT_GIST_ID",
        "HEARTBEAT_GH_TOKEN",
    )
    for key in env_keys:
        env_val = (os.environ.get(key) or "").strip()
        if env_val:
            cfg[key] = env_val
    return cfg


def resolve_smtp_settings(cfg: dict[str, str]) -> dict[str, object]:
    """Resolve effective SMTP, endpoint, and Gist settings from config dictionary."""
    sender = cfg.get("SMTP_USER") or cfg.get("REPORT_FROM_EMAIL") or DEFAULT_EMAIL
    recipient = cfg.get("REPORT_TO_EMAIL") or sender
    password = (cfg.get("GMAIL_APP_PASSWORD") or cfg.get("SMTP_PASS") or "").replace(" ", "")
    host = cfg.get("SMTP_HOST") or "smtp.gmail.com"
    try:
        port = int(cfg.get("SMTP_PORT") or 465)
    except ValueError:
        port = 465
    base_url = (cfg.get("WEBNET_URL") or DEFAULT_BASE_URL).rstrip("/")
    return {
        "host": host,
        "port": port,
        "sender": sender,
        "recipient": recipient,
        "password": password,
        "base_url": base_url,
        "gist_id": cfg.get("HEARTBEAT_GIST_ID") or "",
        "gh_token": cfg.get("HEARTBEAT_GH_TOKEN") or "",
    }


def _fetch_json(url: str, timeout: float = 5.0) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    host = (urllib.request.urlparse(url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _read_seed_pool_count() -> int:
    rc_path = BASE_DIR / "robots_crawler.py"
    if not rc_path.exists():
        return 200
    try:
        text = rc_path.read_text(encoding="utf-8", errors="ignore")
        start = text.find("PUBLIC_SEED_URLS = [")
        end = text.find("\n]", start) if start != -1 else -1
        if start != -1 and end != -1:
            block = text[start:end]
            urls = [ln for ln in block.splitlines() if "https://" in ln or "http://" in ln]
            if urls:
                return len(urls)
    except Exception:
        pass
    return 200


def _downsample_history(hist: list[dict], max_points: int = 60) -> list[dict]:
    if not hist:
        return []
    n = len(hist)
    step = max(1, n // max_points)
    picked = hist[::step]
    if picked[-1] is not hist[-1]:
        picked.append(hist[-1])
    out = []
    for p in picked[-max_points:]:
        out.append({
            "step": int(p.get("step") or 0),
            "loss": round(float(p.get("loss") or 0.0), 4),
            "ema_loss": round(float(p.get("ema_loss") or p.get("loss") or 0.0), 4),
            "val_loss": round(float(p.get("val_loss") or 0.0), 4),
        })
    return out


def _trim_state_for_cloud(state: dict) -> dict:
    """Keep essential telemetry fields so Gist JSON stays compact."""
    crawler = state.get("crawler") or {}
    robots_full = crawler.get("robots_stats") or {}
    lora = state.get("lora") or {}
    bpe = state.get("bpe_experiment") or {}
    gemini = state.get("gemini") or {}
    grok = state.get("grok") or {}
    recent_docs = [
        {
            "title": str(d.get("title") or "")[:90],
            "source": d.get("source"),
            "quality": round(float(d.get("quality") or 0.0), 3),
            "chars": int(d.get("chars") or 0),
            "url": str(d.get("url") or "")[:160],
        }
        for d in (crawler.get("docs") or [])[:5]
    ]
    recent_events = [
        {
            "status": e.get("status"),
            "detail": str(e.get("detail") or "")[:110],
            "url": str(e.get("url") or "")[:140],
            "ok": bool(e.get("ok", True)),
        }
        for e in (crawler.get("events") or [])[:6]
    ]
    return {
        "arch": state.get("arch"),
        "param_count": state.get("param_count"),
        "seed_pool_count": _read_seed_pool_count(),
        "running": state.get("running"),
        "speed_mode": state.get("speed_mode"),
        "step": state.get("step"),
        "tokens_seen": state.get("tokens_seen"),
        "initial_loss": state.get("initial_loss"),
        "ema_loss": state.get("ema_loss"),
        "bpc": state.get("bpc"),
        "perplexity": state.get("perplexity"),
        "ema_acc": state.get("ema_acc"),
        "val_loss": state.get("val_loss"),
        "best_val_loss": state.get("best_val_loss"),
        "grad_norm_raw": state.get("grad_norm_raw"),
        "ema_grad_norm": state.get("ema_grad_norm"),
        "clip_rate": state.get("clip_rate"),
        "z_loss": state.get("z_loss"),
        "max_logit": state.get("max_logit"),
        "lr": state.get("lr"),
        "lr_scale": state.get("lr_scale"),
        "loss_history": _downsample_history(list(state.get("loss_history") or [])),
        "val_metrics": state.get("val_metrics") or {},
        "checkpoint": state.get("checkpoint") or {},
        "regression_alert": state.get("regression_alert") or {},
        "domain_boosts": state.get("domain_boosts") or {},
        "lora": {
            "status": lora.get("status"),
            "step": lora.get("step"),
            "auto_train": lora.get("auto_train"),
        },
        "bpe_experiment": {
            "status": bpe.get("status"),
            "vocab_size": bpe.get("vocab_size"),
            "step": bpe.get("step"),
            "ema_loss": bpe.get("ema_loss"),
        },
        "code_benchmark": {
            "best_pass_pct": (state.get("code_benchmark") or {}).get("best_pass_pct"),
            "latest": (state.get("code_benchmark") or {}).get("latest"),
        },
        "gemini": {"configured": gemini.get("configured"), "model": gemini.get("model")},
        "grok": {
            "configured": grok.get("configured"),
            "model": grok.get("model"),
            "cycles_completed": grok.get("cycles_completed"),
            "lessons_injected": grok.get("lessons_injected"),
        },
        "crawler": {
            "auto_crawl": crawler.get("auto_crawl"),
            "source_mode": crawler.get("source_mode"),
            "status": crawler.get("status"),
            "total_pages": crawler.get("total_pages"),
            "total_chars": crawler.get("total_chars"),
            "rejected_quality": crawler.get("rejected_quality"),
            "rejected_dup": crawler.get("rejected_dup"),
            "active_docs": crawler.get("active_docs"),
            "enabled_sources": crawler.get("enabled_sources") or [],
            "docs": recent_docs,
            "events": recent_events,
            "robots_stats": {"stats": robots_full.get("stats") or {}},
        },
    }


def _trim_benchmark_for_cloud(benchmark: dict) -> dict:
    latest = benchmark.get("latest") or {}
    return {"latest": latest}


def collect_telemetry(base_url: str = DEFAULT_BASE_URL, timeout: float = 12.0) -> dict:
    """Query live WebNet v2 endpoints and return a normalized snapshot."""
    now_ts = time.time()
    captured_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    try:
        state = _fetch_json(f"{base_url}/api/state", timeout=timeout)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return {
            "online": False,
            "captured_ts": now_ts,
            "captured_at": captured_at,
            "base_url": base_url,
            "error": str(exc),
        }

    archive: dict = {}
    benchmark: dict = {}
    robots: dict = {}
    for key, path in (
        ("archive", "/api/archive/stats"),
        ("benchmark", "/api/benchmark"),
        ("robots", "/api/crawler/robots"),
    ):
        try:
            data = _fetch_json(f"{base_url}{path}", timeout=timeout)
            if key == "archive":
                archive = data
            elif key == "benchmark":
                benchmark = data
            else:
                robots = data
        except Exception:
            pass

    return {
        "online": True,
        "captured_ts": now_ts,
        "captured_at": captured_at,
        "base_url": base_url,
        "state": _trim_state_for_cloud(state),
        "archive": archive,
        "benchmark": _trim_benchmark_for_cloud(benchmark),
        "robots": {"stats": robots.get("stats") or {}},
    }


def _gist_request(
    method: str,
    gist_id: str,
    gh_token: str,
    payload: dict | None = None,
    timeout: float = 12.0,
    max_attempts: int = 3,
) -> dict:
    url = f"https://api.github.com/gists/{gist_id}"
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {gh_token}",
        "User-Agent": "WebNet-Email-Reporter",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code < 500 and exc.code != 429:
                raise
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_exc = exc
        if attempt + 1 < max_attempts:
            time.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def read_gist_state(gist_id: str, gh_token: str) -> dict:
    """Fetch telemetry JSON payload stored in the private GitHub Gist."""
    if not gist_id or not gh_token:
        return {}
    gist = _gist_request("GET", gist_id, gh_token)
    files = gist.get("files") or {}
    entry = files.get(GIST_FILENAME) or {}
    raw = entry.get("content") or "{}"
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def write_gist_state(gist_id: str, gh_token: str, state_doc: dict) -> None:
    """Update the private GitHub Gist with latest heartbeat and email timestamps."""
    if not gist_id or not gh_token:
        return
    payload = {"files": {GIST_FILENAME: {"content": json.dumps(state_doc, indent=2)}}}
    _gist_request("PATCH", gist_id, gh_token, payload=payload)


def _fmt_num(value: object, decimals: int = 0) -> str:
    if value is None:
        return "N/A"
    try:
        num = float(value)
        if decimals == 0:
            return f"{int(round(num)):,}"
        return f"{num:,.{decimals}f}"
    except (TypeError, ValueError):
        return html.escape(str(value))


def _clamp_pct(val: float) -> float:
    return max(0.0, min(100.0, float(val)))


def compute_training_percentages(snapshot: dict) -> dict[str, object]:
    """Derive 0-100% training, generalization, and corpus metrics strictly from telemetry."""
    st = snapshot.get("state") or {}
    bm = snapshot.get("benchmark") or st.get("fixed_benchmark") or {}
    latest_bm = bm.get("latest") or {}
    crawler = st.get("crawler") or {}
    rb_stats = (
        (snapshot.get("robots") or {}).get("stats")
        or (crawler.get("robots_stats") or {}).get("stats")
        or {}
    )

    init_loss = float(st.get("initial_loss") or 4.585)
    if init_loss <= 0:
        init_loss = 4.585
    ema_loss = float(st.get("ema_loss") or init_loss)
    val_loss = float(st.get("val_loss") or init_loss)
    bench_loss = float(latest_bm.get("bench_loss") or init_loss)

    tokens_seen = max(0, int(st.get("tokens_seen") or 0))
    milestone_tokens = 100_000_000
    while tokens_seen >= milestone_tokens:
        milestone_tokens += 100_000_000
    token_milestone_pct = _clamp_pct((tokens_seen / milestone_tokens) * 100.0)

    loss_reduction_pct = _clamp_pct(((init_loss - ema_loss) / init_loss) * 100.0)
    val_reduction_pct = _clamp_pct(((init_loss - val_loss) / init_loss) * 100.0)
    bench_reduction_pct = _clamp_pct(((init_loss - bench_loss) / init_loss) * 100.0)

    accepted = float(crawler.get("total_pages") or 0.0)
    rej_q = float(crawler.get("rejected_quality") or 0.0)
    rej_d = float(crawler.get("rejected_dup") or 0.0)
    total_seen = accepted + rej_q + rej_d
    corpus_yield_pct = _clamp_pct((accepted / total_seen) * 100.0) if total_seen > 0 else 0.0

    pages_in_run = float(rb_stats.get("pages_in_run") or 0.0)
    max_pages_run = max(1.0, float(rb_stats.get("max_pages_per_run") or 1000.0))
    crawl_run_pct = _clamp_pct((pages_in_run / max_pages_run) * 100.0)

    ema_acc_pct = round(_clamp_pct(float(st.get("ema_acc") or 0.0)), 1)
    val_acc_pct = round(_clamp_pct(float((st.get("val_metrics") or {}).get("val_acc") or 0.0)), 1)
    bench_acc_pct = round(_clamp_pct(float(latest_bm.get("bench_acc") or 0.0)), 1)
    overall_mastery_pct = round(
        (loss_reduction_pct + val_reduction_pct + ema_acc_pct + bench_acc_pct) / 4.0,
        1,
    )

    return {
        "initial_loss": init_loss,
        "tokens_seen": tokens_seen,
        "milestone_tokens": milestone_tokens,
        "token_milestone_pct": round(token_milestone_pct, 1),
        "loss_reduction_pct": round(loss_reduction_pct, 1),
        "val_reduction_pct": round(val_reduction_pct, 1),
        "bench_reduction_pct": round(bench_reduction_pct, 1),
        "ema_acc_pct": ema_acc_pct,
        "val_acc_pct": val_acc_pct,
        "bench_acc_pct": bench_acc_pct,
        "overall_mastery_pct": overall_mastery_pct,
        "corpus_yield_pct": round(corpus_yield_pct, 1),
        "crawl_run_pct": round(crawl_run_pct, 1),
    }


def _progress_bar_row(label: str, pct: float, detail: str, color: str = "#2563eb") -> str:
    safe_pct = _clamp_pct(pct)
    return (
        "<tr>"
        "<td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;width:30%;'>"
        f"{html.escape(label)}</td>"
        "<td style='padding:7px 10px;border:1px solid #cbd5e1;'>"
        "<div style='background:#e2e8f0;border-radius:999px;height:12px;width:100%;overflow:hidden;'>"
        f"<div style='background:{color};height:12px;width:{safe_pct:.1f}%;border-radius:999px;'></div>"
        "</div>"
        f"<div style='margin-top:4px;font-size:11.5px;color:#475569;'>"
        f"<strong style='color:#0f172a;'>{safe_pct:.1f}%</strong> &mdash; {html.escape(detail)}</div>"
        "</td></tr>"
    )


def _flow_box(title: str, subtitle: str, bg: str, border: str, title_color: str = "#0f172a") -> str:
    return (
        f"<td style='background:{bg};border:1px solid {border};border-radius:6px;"
        "padding:8px 6px;text-align:center;vertical-align:top;width:17%;'>"
        f"<div style='font-size:11.5px;font-weight:700;color:{title_color};'>{html.escape(title)}</div>"
        f"<div style='font-size:10.5px;color:#334155;margin-top:3px;'>{html.escape(subtitle)}</div>"
        "</td>"
    )


def _arrow_cell(symbol: str = "&rarr;") -> str:
    return (
        "<td style='text-align:center;vertical-align:middle;font-size:15px;"
        f"font-weight:700;color:#64748b;padding:0 2px;'>{symbol}</td>"
    )


def _render_visual_diagrams(snapshot: dict, pcts: dict[str, object]) -> str:
    """Render Gmail-safe HTML flowcharts & architecture diagrams with live telemetry."""
    st = snapshot.get("state") or {}
    ar = snapshot.get("archive") or {}
    bm = snapshot.get("benchmark") or st.get("fixed_benchmark") or {}
    latest_bm = bm.get("latest") or {}
    reg = st.get("regression_alert") or latest_bm.get("regression") or {}
    crawler = st.get("crawler") or {}
    rb = (snapshot.get("robots") or {}).get("stats") or (crawler.get("robots_stats") or {}).get("stats") or {}

    step_str = _fmt_num(st.get("step", 0))
    docs_str = _fmt_num(ar.get("total_docs", 0))
    bench_acc = _fmt_num(latest_bm.get("bench_acc"), 1)
    ema_loss = _fmt_num(st.get('ema_loss'), 4)
    allowed_n = _fmt_num(rb.get("robots_allowed", 0))
    frontier_n = _fmt_num(rb.get("frontier_size", 0))
    reg_msg = "Healthy" if not reg.get("active") else "Alert"

    seed_n = int(st.get("seed_pool_count") or _read_seed_pool_count())
    pipeline_chart = (
        "<table style='width:100%;border-collapse:separate;border-spacing:0 6px;margin-bottom:14px;'><tr>"
        + _flow_box("1. Live Feeds", f"8 APIs + {seed_n} Seeds", "#eff6ff", "#93c5fd", "#1d4ed8")
        + _arrow_cell()
        + _flow_box("2. Robots & SSRF", f"Allow:{allowed_n} | Q:{frontier_n}", "#f0fdf4", "#86efac", "#15803d")
        + _arrow_cell()
        + _flow_box("3. SQLite + Corpus", f"{docs_str} Docs Stored", "#fefce8", "#fde047", "#a16207")
        + _arrow_cell()
        + _flow_box("4. InternetNetV2", f"Step {step_str} | {ema_loss}", "#faf5ff", "#d8b4fe", "#7e22ce")
        + _arrow_cell()
        + _flow_box("5. 16-Doc Bench", f"{bench_acc}% ({reg_msg})", "#fff1f2", "#fda4af", "#be123c")
        + "</tr></table>"
    )

    backprop_and_failover = (
        "<table style='width:100%;border-collapse:separate;border-spacing:0 6px;margin-bottom:18px;'>"
        "<tr>"
        + _flow_box("Phase 1: Forward", "RoPE + 10L SwiGLU", "#f8fafc", "#cbd5e1")
        + _arrow_cell()
        + _flow_box("Phase 2: Loss", f"CE + Z-Loss ({pcts['loss_reduction_pct']}% cut)", "#f8fafc", "#cbd5e1")
        + _arrow_cell()
        + _flow_box("Phase 3: Backward", f"Grad {_fmt_num(st.get('ema_grad_norm'), 3)}", "#f8fafc", "#cbd5e1")
        + _arrow_cell()
        + _flow_box("Phase 4: AdamW", "Clip 1.25 + EMA", "#f8fafc", "#cbd5e1")
        + _arrow_cell()
        + _flow_box("Cloud Failover", "Win 5m <-> GH Cloud", "#ecfeff", "#67e8f9", "#0e7490")
        + "</tr></table>"
    )

    return (
        "<h2 style='margin:20px 0 8px 0;font-size:15.5px;color:#0f172a;"
        "border-bottom:2px solid #e2e8f0;padding-bottom:5px;'>"
        "2. Live Architecture &amp; Training Flowcharts</h2>"
        "<p style='margin:0 0 8px 0;font-size:12px;color:#475569;'>"
        "<strong>Pipeline Flow:</strong> Ingestion &rarr; Security &rarr; Archive &rarr; Autograd &rarr; Benchmark</p>"
        + pipeline_chart
        + "<p style='margin:6px 0 8px 0;font-size:12px;color:#475569;'>"
        "<strong>Execution Loop:</strong> 4-Phase PyTorch Step &amp; Always-On Cloud Reporting</p>"
        + backprop_and_failover
    )


def _render_source_bars(by_source: list[dict], total_docs: int) -> str:
    if not by_source:
        return "<p style='font-size:13px;color:#475569;'>No archive source statistics available.</p>"
    denom = max(1, int(total_docs or 0))
    rows = []
    for item in by_source[:11]:
        src = str(item.get("source") or "unknown")
        cnt = int(item.get("count") or 0)
        chars = int(item.get("chars") or 0)
        share = _clamp_pct((cnt / denom) * 100.0)
        rows.append(
            "<tr>"
            "<td style='padding:5px 8px;border:1px solid #cbd5e1;font-weight:600;width:22%;'>"
            f"{html.escape(src)}</td>"
            "<td style='padding:5px 8px;border:1px solid #cbd5e1;width:46%;'>"
            "<div style='background:#e2e8f0;border-radius:999px;height:10px;width:100%;overflow:hidden;'>"
            f"<div style='background:#0f766e;height:10px;width:{share:.1f}%;border-radius:999px;'></div>"
            "</div></td>"
            f"<td style='padding:5px 8px;border:1px solid #cbd5e1;text-align:right;font-size:12px;'>"
            f"<strong>{_fmt_num(cnt)}</strong> ({share:.1f}%) &bull; {_fmt_num(chars)} ch</td>"
            "</tr>"
        )
    return (
        "<table style='width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:18px;'>"
        + "".join(rows)
        + "</tbody></table>"
    ).replace("<table style='width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:18px;'>",
              "<table style='width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:18px;'><tbody>", 1)


def render_inline_images(
    snapshot: dict,
    is_offline: bool = False,
    age_min: float | None = None,
) -> dict[str, bytes]:
    """Render genuine dark-theme observatory PNG charts/diagrams for inline email embedding."""
    if not snapshot.get("state"):
        return {}
    pcts = compute_training_percentages(snapshot)
    return {
        "pipeline_diagram": png_charts.render_pipeline_diagram_png(
            snapshot, pcts, is_offline=is_offline, age_min=age_min
        ),
        "loss_chart": png_charts.render_loss_chart_png(snapshot),
        "domain_chart": png_charts.render_domain_bars_png(snapshot),
    }


def _kpi_card(label: str, main_val: str, sub_val: str, border_color: str, accent_color: str) -> str:
    return (
        "<td style='width:24%;background:#f8fafc;border:1px solid #cbd5e1;"
        f"border-top:4px solid {border_color};border-radius:6px;padding:10px 8px;vertical-align:top;'>"
        f"<div style='font-size:10.5px;text-transform:uppercase;letter-spacing:0.6px;color:#64748b;"
        f"font-weight:700;'>{html.escape(label)}</div>"
        f"<div style='font-size:18px;font-weight:700;color:{accent_color};margin:4px 0 2px 0;'>"
        f"{html.escape(main_val)}</div>"
        f"<div style='font-size:11px;color:#475569;'>{html.escape(sub_val)}</div>"
        "</td>"
    )


def _render_recent_activity(crawler: dict) -> str:
    docs = list(crawler.get("docs") or [])[:5]
    events = list(crawler.get("events") or [])[:6]
    parts: list[str] = []

    if docs:
        d_rows = []
        for idx, d in enumerate(docs):
            bg = "background:#f8fafc;" if idx % 2 else ""
            title = html.escape(str(d.get("title") or "Untitled")[:70])
            url = html.escape(str(d.get("url") or ""))
            src = html.escape(str(d.get("source") or "web"))
            chars = _fmt_num(d.get("chars"))
            qual = _fmt_num(d.get("quality"), 2)
            link_html = f"<a href='{url}' style='color:#2563eb;text-decoration:none;'>{title}</a>" if url else title
            d_rows.append(
                f"<tr style='{bg}'>"
                f"<td style='padding:6px 8px;border:1px solid #cbd5e1;'>{link_html}</td>"
                f"<td style='padding:6px 8px;border:1px solid #cbd5e1;'><code>{src}</code></td>"
                f"<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>{chars}</td>"
                f"<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>{qual}</td>"
                "</tr>"
            )
        parts.append(
            "<p style='margin:14px 0 6px 0;font-size:12px;font-weight:600;color:#334155;'>"
            "Latest Ingested Knowledge Documents</p>"
            "<table style='width:100%;border-collapse:collapse;font-size:12px;margin-bottom:14px;'>"
            "<thead><tr style='background:#334155;color:#ffffff;'>"
            "<th style='padding:6px 8px;border:1px solid #475569;text-align:left;'>Title &amp; Source Link</th>"
            "<th style='padding:6px 8px;border:1px solid #475569;text-align:left;'>Feed</th>"
            "<th style='padding:6px 8px;border:1px solid #475569;text-align:right;'>Chars</th>"
            "<th style='padding:6px 8px;border:1px solid #475569;text-align:right;'>Quality</th>"
            "</tr></thead><tbody>" + "".join(d_rows) + "</tbody></table>"
        )

    if events:
        e_rows = []
        for idx, ev in enumerate(events):
            bg = "background:#f8fafc;" if idx % 2 else ""
            st_lbl = html.escape(str(ev.get("status") or "Event"))
            detail = html.escape(str(ev.get("detail") or "")[:95])
            badge_bg = "#dcfce7" if ev.get("ok", True) else "#fee2e2"
            badge_fg = "#166534" if ev.get("ok", True) else "#991b1b"
            e_rows.append(
                f"<tr style='{bg}'>"
                f"<td style='padding:5px 8px;border:1px solid #cbd5e1;white-space:nowrap;'>"
                f"<span style='background:{badge_bg};color:{badge_fg};padding:2px 6px;border-radius:4px;"
                f"font-size:11px;font-weight:600;'>{st_lbl}</span></td>"
                f"<td style='padding:5px 8px;border:1px solid #cbd5e1;font-size:11.5px;'>{detail}</td>"
                "</tr>"
            )
        parts.append(
            "<p style='margin:10px 0 6px 0;font-size:12px;font-weight:600;color:#334155;'>"
            "Recent Live Crawler &amp; Rate-Limit Events</p>"
            "<table style='width:100%;border-collapse:collapse;font-size:12px;margin-bottom:16px;'>"
            "<tbody>" + "".join(e_rows) + "</tbody></table>"
        )
    return "".join(parts)


def _render_online_sections(snapshot: dict) -> tuple[str, str, str]:
    """Render shared text and HTML telemetry blocks for a snapshot containing state."""
    st = snapshot.get("state") or {}
    ar = snapshot.get("archive") or {}
    bm = snapshot.get("benchmark") or st.get("fixed_benchmark") or {}
    latest_bm = bm.get("latest") or {}
    reg = st.get("regression_alert") or latest_bm.get("regression") or {}
    crawler = st.get("crawler") or {}
    rb_stats = (snapshot.get("robots") or {}).get("stats") or (crawler.get("robots_stats") or {}).get("stats") or {}
    ckpt = st.get("checkpoint") or {}
    val_metrics = st.get("val_metrics") or {}
    lora = st.get("lora") or {}
    bpe = st.get("bpe_experiment") or {}
    gemini = st.get("gemini") or {}
    grok = st.get("grok") or {}
    boosts = st.get("domain_boosts") or {}
    step = st.get("step", 0)
    pcts = compute_training_percentages(snapshot)
    milestone_m = int(round(int(pcts["milestone_tokens"]) / 1_000_000))
    tokens_m = float(pcts["tokens_seen"]) / 1_000_000.0

    text_lines = [
        f"Running: {st.get('running')} | Auto-Crawl: {crawler.get('auto_crawl')} | Mode: {st.get('speed_mode')}",
        f"Step: {_fmt_num(step)} | Tokens Seen: {_fmt_num(st.get('tokens_seen'))} "
        f"({pcts['token_milestone_pct']}% of {milestone_m}M milestone)",
        f"100% Scale -> Loss Reduction: {pcts['loss_reduction_pct']}% | "
        f"Train Acc: {pcts['ema_acc_pct']}% | Val Acc: {pcts['val_acc_pct']}% | "
        f"Bench Acc: {pcts['bench_acc_pct']}%",
        f"EMA Loss: {_fmt_num(st.get('ema_loss'), 4)} | Val Loss: {_fmt_num(st.get('val_loss'), 4)} "
        f"(Best: {_fmt_num(st.get('best_val_loss'), 4)})",
        (
            f"Fixed Benchmark: {_fmt_num(latest_bm.get('bench_loss'), 4)} loss | "
            f"{_fmt_num(latest_bm.get('bench_bpb'), 3)} bpb | "
            f"{_fmt_num(latest_bm.get('bench_acc'), 1)}% acc ({reg.get('message', 'N/A')})"
        ),
        (
            f"Archive: {_fmt_num(ar.get('total_docs'))} docs | "
            f"{_fmt_num(ar.get('total_chars'))} chars | Avg Quality: {_fmt_num(ar.get('avg_quality'), 3)}"
        ),
    ]

    kpi_strip = (
        "<table style='width:100%;border-collapse:separate;border-spacing:6px 0;margin:0 -6px 18px -6px;'><tr>"
        + _kpi_card(
            f"Milestone ({milestone_m}M)",
            f"{pcts['token_milestone_pct']}%",
            f"Step {_fmt_num(step)} ({tokens_m:.1f}M tok)",
            "#2563eb",
            "#1d4ed8",
        )
        + _kpi_card(
            "Loss Learned",
            f"{pcts['loss_reduction_pct']}%",
            f"EMA {_fmt_num(st.get('ema_loss'), 3)} | Acc {pcts['ema_acc_pct']}%",
            "#7c3aed",
            "#6d28d9",
        )
        + _kpi_card(
            "16-Doc Bench",
            f"{pcts['bench_acc_pct']}%",
            f"Loss {_fmt_num(latest_bm.get('bench_loss'), 3)} | {_fmt_num(latest_bm.get('bench_bpb'), 2)} BPB",
            "#059669",
            "#047857",
        )
        + _kpi_card(
            "Knowledge DB",
            f"{_fmt_num(ar.get('total_docs'))}",
            f"{_fmt_num(ar.get('total_chars'))} ch | Q={_fmt_num(ar.get('avg_quality'), 3)}",
            "#d97706",
            "#b45309",
        )
        + "</tr></table>"
    )

    charts_gallery = (
        "<h2 style='margin:18px 0 10px 0;font-size:15.5px;color:#0f172a;"
        "border-bottom:2px solid #e2e8f0;padding-bottom:5px;'>"
        "1. Live Neural Observatory Visual Charts &amp; Diagrams</h2>"
        "<div style='margin-bottom:12px;border-radius:8px;overflow:hidden;border:1px solid #334155;'>"
        "<img src='cid:loss_chart' alt='Training Loss and Generalization Trajectory' "
        "style='display:block;width:100%;max-width:708px;height:auto;'></div>"
        "<div style='margin-bottom:12px;border-radius:8px;overflow:hidden;border:1px solid #334155;'>"
        "<img src='cid:domain_chart' alt='Domain Mastery and Benchmark Breakdown' "
        "style='display:block;width:100%;max-width:708px;height:auto;'></div>"
        "<div style='margin-bottom:18px;border-radius:8px;overflow:hidden;border:1px solid #334155;'>"
        "<img src='cid:pipeline_diagram' alt='WebNet v2 Architecture and Cloud Failover Flowchart' "
        "style='display:block;width:100%;max-width:708px;height:auto;'></div>"
    )

    pct_rows = "".join([
        _progress_bar_row(
            "Overall Neural Mastery (0-100%)",
            float(pcts["overall_mastery_pct"]),
            f"Composite avg of Entropy Cut ({pcts['loss_reduction_pct']}% / "
            f"{pcts['val_reduction_pct']}%) & Acc ({pcts['ema_acc_pct']}% / {pcts['bench_acc_pct']}%)",
            "#0f172a",
        ),
        _progress_bar_row(
            f"Token Milestone ({milestone_m}M)",
            float(pcts["token_milestone_pct"]),
            f"{tokens_m:.2f}M / {milestone_m}.00M tokens processed",
            "#2563eb",
        ),
        _progress_bar_row(
            "Train Entropy Reduction",
            float(pcts["loss_reduction_pct"]),
            f"Reduced cross-entropy from {pcts['initial_loss']:.3f} -> {_fmt_num(st.get('ema_loss'), 4)}",
            "#7c3aed",
        ),
        _progress_bar_row(
            "Validation Entropy Cut",
            float(pcts["val_reduction_pct"]),
            f"Held-out val loss {_fmt_num(st.get('val_loss'), 4)} vs random {pcts['initial_loss']:.3f}",
            "#0284c7",
        ),
        _progress_bar_row(
            "Next-Char Train Accuracy",
            float(pcts["ema_acc_pct"]),
            "EMA next-character prediction accuracy (out of 100%)",
            "#059669",
        ),
        _progress_bar_row(
            "Held-Out Val Accuracy",
            float(pcts["val_acc_pct"]),
            f"Unseen rolling val tails ({_fmt_num(val_metrics.get('val_docs'))} docs)",
            "#0d9488",
        ),
        _progress_bar_row(
            "Locked 16-Doc Bench Acc",
            float(pcts["bench_acc_pct"]),
            f"Bench Loss {_fmt_num(latest_bm.get('bench_loss'), 4)} ({reg.get('message', 'N/A')})",
            "#d97706",
        ),
        _progress_bar_row(
            "Corpus Quality Yield",
            float(pcts["corpus_yield_pct"]),
            f"{_fmt_num(crawler.get('total_pages'))} accepted vs "
            f"{_fmt_num(crawler.get('rejected_quality'))} qual + {_fmt_num(crawler.get('rejected_dup'))} dup",
            "#16a34a",
        ),
        _progress_bar_row(
            "Open-Web Crawl Run Quota",
            float(pcts["crawl_run_pct"]),
            f"{_fmt_num(rb_stats.get('pages_in_run'))} / {_fmt_num(rb_stats.get('max_pages_per_run'))} pages in run",
            "#4f46e5",
        ),
    ])
    pct_section = (
        "<h2 style='margin:0 0 10px 0;font-size:15.5px;color:#0f172a;"
        "border-bottom:2px solid #e2e8f0;padding-bottom:5px;'>"
        "2. Neural Network Mastery Breakdown (100% Scale)</h2>"
        "<table style='width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:18px;'><tbody>"
        + pct_rows
        + "</tbody></table>"
    )

    domain_rows = []
    for idx, dom in enumerate(latest_bm.get("domains") or []):
        bg = "background-color:#f8fafc;" if idx % 2 else ""
        delta = dom.get("delta_vs_best")
        delta_str = f"{float(delta):+0.4f}" if delta is not None else "N/A"
        acc_val = _clamp_pct(float(dom.get("acc") or 0.0))
        d_name = str(dom.get("domain", ""))
        boost_val = boosts.get(d_name)
        boost_str = f"{float(boost_val):.2f}x" if boost_val is not None else "1.00x"
        acc_bar = (
            "<div style='background:#e2e8f0;border-radius:999px;height:8px;width:72px;"
            "display:inline-block;vertical-align:middle;margin-right:6px;overflow:hidden;'>"
            f"<div style='background:#2563eb;height:8px;width:{acc_val:.1f}%;'></div></div>"
            f"{acc_val:.1f}%"
        )
        domain_rows.append(
            f"<tr style='{bg}'>"
            f"<td style='padding:6px 8px;border:1px solid #cbd5e1;font-weight:600;'>{html.escape(d_name)}</td>"
            f"<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>"
            f"{_fmt_num(dom.get('loss'), 4)}</td>"
            f"<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>"
            f"{_fmt_num(dom.get('bpb'), 3)}</td>"
            f"<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>"
            f"{_fmt_num(dom.get('ppl'), 2)}</td>"
            f"<td style='padding:6px 8px;border:1px solid #cbd5e1;white-space:nowrap;'>{acc_bar}</td>"
            f"<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>"
            f"{html.escape(delta_str)}</td>"
            f"<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>"
            f"{html.escape(boost_str)}</td>"
            "</tr>"
        )
    domain_table = (
        "<table style='width:100%;border-collapse:collapse;font-size:12px;margin-bottom:14px;'>"
        "<thead><tr style='background-color:#1e293b;color:#ffffff;'>"
        "<th style='padding:7px 8px;border:1px solid #334155;text-align:left;'>Domain</th>"
        "<th style='padding:7px 8px;border:1px solid #334155;text-align:right;'>Loss</th>"
        "<th style='padding:7px 8px;border:1px solid #334155;text-align:right;'>BPB</th>"
        "<th style='padding:7px 8px;border:1px solid #334155;text-align:right;'>PPL</th>"
        "<th style='padding:7px 8px;border:1px solid #334155;text-align:left;'>Acc (100%)</th>"
        "<th style='padding:7px 8px;border:1px solid #334155;text-align:right;'>Delta</th>"
        "<th style='padding:7px 8px;border:1px solid #334155;text-align:right;'>Boost</th>"
        "</tr></thead><tbody>"
        + "".join(domain_rows)
        + "</tbody></table>"
        if domain_rows
        else "<p style='font-size:13px;color:#475569;'>No fixed benchmark domain breakdown available yet.</p>"
    )

    val_rows = []
    for idx, vd in enumerate(val_metrics.get("domains") or []):
        bg = "background-color:#f8fafc;" if idx % 2 else ""
        val_rows.append(
            f"<tr style='{bg}'>"
            f"<td style='padding:6px 8px;border:1px solid #cbd5e1;font-weight:600;'>"
            f"{html.escape(str(vd.get('domain', '')))}</td>"
            f"<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>"
            f"{_fmt_num(vd.get('docs'))}</td>"
            f"<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>"
            f"{_fmt_num(vd.get('loss'), 3)}</td>"
            f"<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>"
            f"{_fmt_num(vd.get('bpc'), 3)}</td>"
            f"<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>"
            f"{_fmt_num(vd.get('ppl'), 1)}</td>"
            f"<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>"
            f"{_fmt_num(vd.get('acc'), 1)}%</td>"
            "</tr>"
        )
    val_table = (
        "<p style='margin:0 0 6px 0;font-size:12px;font-weight:600;color:#334155;'>"
        "Rolling Held-Out Validation Breakdown</p>"
        "<table style='width:100%;border-collapse:collapse;font-size:12px;margin-bottom:18px;'>"
        "<thead><tr style='background:#334155;color:#ffffff;'>"
        "<th style='padding:6px 8px;border:1px solid #475569;text-align:left;'>Domain</th>"
        "<th style='padding:6px 8px;border:1px solid #475569;text-align:right;'>Docs</th>"
        "<th style='padding:6px 8px;border:1px solid #475569;text-align:right;'>Loss</th>"
        "<th style='padding:6px 8px;border:1px solid #475569;text-align:right;'>BPC</th>"
        "<th style='padding:6px 8px;border:1px solid #475569;text-align:right;'>PPL</th>"
        "<th style='padding:6px 8px;border:1px solid #475569;text-align:right;'>Acc</th>"
        "</tr></thead><tbody>" + "".join(val_rows) + "</tbody></table>"
        if val_rows
        else ""
    )

    diagrams_html = _render_visual_diagrams(snapshot, pcts)
    source_bars = _render_source_bars(ar.get("by_source") or [], int(ar.get("total_docs") or 0))
    activity_html = _render_recent_activity(crawler)

    sections_html = (
        kpi_strip
        + charts_gallery
        + pct_section
        + diagrams_html
        + "<h2 style='margin:20px 0 10px 0;font-size:15.5px;color:#0f172a;"
        "border-bottom:2px solid #e2e8f0;padding-bottom:5px;'>"
        "4. Model Internals, Optimizer &amp; AI Subsystems</h2>"
        "<table style='width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:18px;'><tbody>"
        "<tr style='background:#f8fafc;'>"
        "<td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;width:34%;'>"
        "Architecture &amp; Runtime</td>"
        "<td style='padding:7px 10px;border:1px solid #cbd5e1;'>"
        f"<code>{html.escape(str(st.get('arch', '96d · 4h · 10L · ctx768')))}</code>"
        f" ({_fmt_num(st.get('param_count', 1117344))} params) &bull; Running: <strong>"
        f"{html.escape(str(st.get('running')))}</strong> &bull; Speed: <code>"
        f"{html.escape(str(st.get('speed_mode', 'N/A')))}</code></td></tr>"
        "<tr><td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;'>Step &amp; Checkpoints</td>"
        f"<td style='padding:7px 10px;border:1px solid #cbd5e1;'>Step <strong>{_fmt_num(step)}</strong>"
        f" &bull; Tokens: <strong>{_fmt_num(st.get('tokens_seen'))}</strong>"
        f" &bull; Saved Step: <strong>{_fmt_num(ckpt.get('last_saved_step'))}</strong>"
        f" &bull; Best Val: <strong>{_fmt_num(st.get('best_val_loss'), 4)}</strong></td></tr>"
        "<tr style='background:#f8fafc;'>"
        "<td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;'>Optimizer &amp; Gradients</td>"
        f"<td style='padding:7px 10px;border:1px solid #cbd5e1;'>LR: <strong>{_fmt_num(st.get('lr'), 6)}</strong>"
        f" ({_fmt_num(st.get('lr_scale'), 2)}x) &bull; Raw/EMA Grad: <strong>"
        f"{_fmt_num(st.get('grad_norm_raw'), 3)} / {_fmt_num(st.get('ema_grad_norm'), 3)}</strong>"
        f" &bull; Clip: <strong>{_fmt_num(st.get('clip_rate'), 1)}%</strong></td></tr>"
        "<tr><td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;'>Logits &amp; Generalization</td>"
        f"<td style='padding:7px 10px;border:1px solid #cbd5e1;'>Z-Loss: <strong>{_fmt_num(st.get('z_loss'), 5)}"
        f"</strong> &bull; Max |Logit|: <strong>{_fmt_num(st.get('max_logit'), 2)}</strong>"
        f" &bull; BPC/PPL: <strong>{_fmt_num(st.get('bpc'), 3)} / {_fmt_num(st.get('perplexity'), 2)}</strong>"
        "</td></tr>"
        "<tr style='background:#f8fafc;'>"
        "<td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;'>AI Bridges &amp; Labs</td>"
        f"<td style='padding:7px 10px;border:1px solid #cbd5e1;'>LoRA: <code>"
        f"{html.escape(str(lora.get('status', 'idle')))}</code> (step {_fmt_num(lora.get('step', 0))}) &bull; "
        f"BPE ({_fmt_num(bpe.get('vocab_size', 4096))}): "
        f"<code>{html.escape(str(bpe.get('status', 'idle')))}</code> (step {_fmt_num(bpe.get('step', 0))})"
        f" &bull; Gemini: <strong>{'Ready' if gemini.get('configured') else 'Off'}</strong>"
        f" &bull; Grok Cycles: <strong>{_fmt_num(grok.get('cycles_completed', 0))}</strong>"
        + (
            " &bull; Code Pass@1: <strong>"
            + _fmt_num(((st.get("code_benchmark") or {}).get("latest") or {}).get("pass_at_1_pct"), 1)
            + "%</strong> (Syntax "
            + _fmt_num(((st.get("code_benchmark") or {}).get("latest") or {}).get("syntax_ok_pct"), 0)
            + "%)"
            if ((st.get("code_benchmark") or {}).get("latest"))
            else ""
        )
        + "</td></tr>"
        "</tbody></table>"
        "<h2 style='margin:20px 0 10px 0;font-size:15.5px;color:#0f172a;"
        "border-bottom:2px solid #e2e8f0;padding-bottom:5px;'>"
        "5. Dual Evaluation: Fixed 16-Passage Benchmark &amp; Rolling Val</h2>"
        + domain_table
        + val_table
        + "<h2 style='margin:20px 0 10px 0;font-size:15.5px;color:#0f172a;"
        "border-bottom:2px solid #e2e8f0;padding-bottom:5px;'>"
        "6. SQLite FTS5 Knowledge Archive &amp; WebNetBot Crawler</h2>"
        "<table style='width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:12px;'><tbody>"
        "<tr style='background:#f8fafc;'>"
        "<td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;width:34%;'>SQLite FTS5 Archive</td>"
        f"<td style='padding:7px 10px;border:1px solid #cbd5e1;'><strong>{_fmt_num(ar.get('total_docs'))}</strong>"
        f" docs &bull; <strong>{_fmt_num(ar.get('total_chars'))}</strong> chars"
        f" &bull; Avg Quality: <strong>{_fmt_num(ar.get('avg_quality'), 3)}</strong>"
        f" &bull; DB Size: <strong>{_fmt_num(ar.get('db_kb'), 1)} KB</strong></td></tr>"
        "<tr><td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;'>Corpus Yield &amp; Dedup</td>"
        f"<td style='padding:7px 10px;border:1px solid #cbd5e1;'>Accepted: <strong>"
        f"{_fmt_num(crawler.get('total_pages'))}</strong> ({pcts['corpus_yield_pct']}%) &bull; Rejected Qual: <strong>"
        f"{_fmt_num(crawler.get('rejected_quality'))}</strong> &bull; Rejected Dup: <strong>"
        f"{_fmt_num(crawler.get('rejected_dup'))}</strong></td></tr>"
        "<tr style='background:#f8fafc;'>"
        "<td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;'>Robots.txt Safeguards</td>"
        f"<td style='padding:7px 10px;border:1px solid #cbd5e1;'>Allowed: <strong>"
        f"{_fmt_num(rb_stats.get('robots_allowed'))}</strong> &bull; Blocked: <strong>"
        f"{_fmt_num(rb_stats.get('robots_blocked'))}</strong> &bull; Sitemaps Pending: <strong>"
        f"{_fmt_num(rb_stats.get('pending_sitemaps'))}</strong> &bull; Frontier: <strong>"
        f"{_fmt_num(rb_stats.get('frontier_size'))}</strong> &bull; 429/403: <strong>"
        f"{_fmt_num(rb_stats.get('errors_429'))} / {_fmt_num(rb_stats.get('errors_403'))}</strong></td></tr>"
        "</tbody></table>"
        "<p style='margin:0 0 6px 0;font-size:12px;font-weight:600;color:#334155;'>"
        "Archive Composition by Source (% of Stored Docs)</p>"
        + source_bars
        + activity_html
    )
    return str(step), "\n".join(text_lines), sections_html


def _wrap_html_card(
    header_bg: str,
    eyebrow: str,
    heading: str,
    subline: str,
    banner_html: str,
    body_html: str,
    footer_note: str,
) -> str:
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'></head>"
        "<body style='margin:0;padding:0;background-color:#f4f6f9;"
        "font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,Arial,sans-serif;"
        "color:#1e293b;line-height:1.55;'>"
        "<div style='max-width:760px;margin:24px auto;background:#ffffff;"
        "border:1px solid #cbd5e1;border-radius:8px;overflow:hidden;'>"
        f"<div style='background:{header_bg};color:#ffffff;padding:20px 26px;'>"
        f"<p style='margin:0 0 4px 0;font-size:12px;letter-spacing:1.1px;text-transform:uppercase;"
        f"color:#cbd5e1;'>{eyebrow}</p>"
        f"<h1 style='margin:0;font-size:20px;font-weight:600;color:#ffffff;'>{heading}</h1>"
        f"<p style='margin:6px 0 0 0;font-size:13px;color:#e2e8f0;'>{subline}</p>"
        "</div><div style='padding:22px 26px;'>"
        f"{banner_html}{body_html}"
        f"<p style='margin:18px 0 0 0;font-size:12px;color:#64748b;'>{footer_note}</p>"
        "</div></div></body></html>"
    )


def build_report(snapshot: dict) -> tuple[str, str, str]:
    """Return `(subject, plain_text_body, html_body)` from a local telemetry snapshot."""
    captured_at = str(snapshot.get("captured_at") or "")
    if not snapshot.get("online"):
        err = str(snapshot.get("error") or "Server unreachable")
        subject = "WebNet v2 Progress Report - Server Offline"
        text_body = (
            f"WebNet v2 Progress Report ({captured_at})\n"
            f"Status: OFFLINE ({snapshot.get('base_url')})\n"
            f"Error: {err}\n"
            "Run start_fulltime.bat to restart the background service.\n"
        )
        body_html = (
            f"<p>Could not reach <code>{html.escape(str(snapshot.get('base_url')))}</code>.</p>"
            f"<p><strong>Reason:</strong> {html.escape(err)}</p>"
            "<p>Run <code>start_fulltime.bat</code> to restart WebNet v2.</p>"
        )
        html_body = _wrap_html_card(
            header_bg="#991b1b",
            eyebrow="WebNet v2 Standalone Reporter",
            heading="Progress Report &mdash; Server Offline",
            subline=f"Checked at {html.escape(captured_at)}",
            banner_html="",
            body_html=body_html,
            footer_note="Sent autonomously by email_reporter.py (standalone, without Antigravity).",
        )
        return subject, text_body, html_body

    step_str, metrics_text, sections_html = _render_online_sections(snapshot)
    st = snapshot.get("state") or {}
    subject = f"WebNet v2 Progress Report - Step {step_str}"
    text_body = f"WebNet v2 Progress Report ({captured_at})\n{metrics_text}\n"
    html_body = _wrap_html_card(
        header_bg="#0f172a",
        eyebrow="WebNet v2 Standalone Reporter",
        heading=f"Progress Report &mdash; Step {_fmt_num(step_str)}",
        subline=f"Captured at {html.escape(captured_at)} &bull; Mode: {html.escape(str(st.get('speed_mode', 'N/A')))}",
        banner_html="",
        body_html=sections_html,
        footer_note="Sent autonomously by email_reporter.py (standalone, without Antigravity).",
    )
    return subject, text_body, html_body


def build_cloud_report(gist_state: dict, now_ts: float | None = None) -> tuple[str, str, str]:
    """Build report sent from GitHub Actions cloud when the laptop is offline or stale."""
    now = now_ts if now_ts is not None else time.time()
    checked_utc = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    last_hb_ts = float(gist_state.get("last_heartbeat_utc") or 0.0)
    last_hb_iso = str(gist_state.get("last_heartbeat_iso") or "Never")
    snapshot = gist_state.get("snapshot") or {}
    age_min = (now - last_hb_ts) / 60.0 if last_hb_ts > 0 else 9999.0
    is_offline = (not snapshot.get("online")) or (age_min >= HEARTBEAT_STALE_SEC / 60.0)

    if snapshot.get("state"):
        step_str, metrics_text, sections_html = _render_online_sections(snapshot)
    else:
        step_str = "Unknown"
        metrics_text = "No previous WebNet snapshot recorded yet."
        sections_html = (
            "<p style='font-size:14px;'>No previous live telemetry snapshot has been synced from the laptop yet.</p>"
        )

    if is_offline:
        age_text = f"{int(round(age_min))} minutes ago" if last_hb_ts > 0 else "No heartbeat yet"
        subject = f"WebNet v2 Offline Alert - Laptop Closed (Last Step {step_str})"
        text_body = (
            f"WebNet v2 Cloud Monitor ({checked_utc})\n"
            "Status: OFFLINE (Laptop shut down / sleeping / WebNet unreachable)\n"
            f"Last Heartbeat: {last_hb_iso} ({age_text})\n\n"
            f"Last Known Snapshot:\n{metrics_text}\n"
        )
        banner = (
            "<div style='background:#fef2f2;border:1px solid #fca5a5;border-radius:6px;"
            "padding:12px 14px;margin-bottom:18px;font-size:13.5px;color:#7f1d1d;'>"
            "<strong>Laptop / WebNet Offline:</strong> No heartbeat received from your Windows laptop "
            f"for <strong>{html.escape(age_text)}</strong> (last seen: "
            f"<code>{html.escape(last_hb_iso)}</code>). Below is the last recorded training state."
            "</div>"
        )
        html_body = _wrap_html_card(
            header_bg="#7f1d1d",
            eyebrow="WebNet v2 Always-On Cloud Monitor",
            heading=f"WebNet System Offline &mdash; Last Step {_fmt_num(step_str)}",
            subline=f"Cloud check at {html.escape(checked_utc)} &bull; Last seen: {html.escape(last_hb_iso)}",
            banner_html=banner,
            body_html=sections_html,
            footer_note="Sent from GitHub Actions cloud monitor (active even when your laptop is shut down).",
        )
        return subject, text_body, html_body

    subject = f"WebNet v2 Cloud Progress Report - Step {step_str}"
    text_body = f"WebNet v2 Cloud Monitor ({checked_utc})\nLast Heartbeat: {last_hb_iso}\n{metrics_text}\n"
    html_body = _wrap_html_card(
        header_bg="#0f172a",
        eyebrow="WebNet v2 Always-On Cloud Monitor",
        heading=f"Progress Report &mdash; Step {_fmt_num(step_str)}",
        subline=f"Cloud check at {html.escape(checked_utc)} &bull; Last heartbeat: {html.escape(last_hb_iso)}",
        banner_html="",
        body_html=sections_html,
        footer_note="Sent from GitHub Actions cloud monitor.",
    )
    return subject, text_body, html_body


def send_smtp_email(
    smtp_settings: dict[str, object],
    subject: str,
    text_body: str,
    html_body: str,
    inline_images: dict[str, bytes] | None = None,
) -> None:
    """Deliver multipart HTML + plain-text email (with optional inline CID PNGs) via Gmail SMTP."""
    password = str(smtp_settings.get("password") or "")
    if not password:
        raise RuntimeError(
            "Missing GMAIL_APP_PASSWORD (or SMTP_PASS) in .env or environment variables."
        )

    sender = str(smtp_settings["sender"])
    recipient = str(smtp_settings["recipient"])
    host = str(smtp_settings["host"])
    port = int(smtp_settings["port"])

    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText(text_body, "plain", "utf-8"))
    alt.attach(MIMEText(html_body, "html", "utf-8"))

    if inline_images:
        msg = MIMEMultipart("related")
        msg.attach(alt)
        for cid, png_bytes in inline_images.items():
            img = MIMEImage(png_bytes, _subtype="png")
            img.add_header("Content-ID", f"<{cid}>")
            img.add_header("Content-Disposition", "inline", filename=f"{cid}.png")
            msg.attach(img)
    else:
        msg = alt

    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient

    context = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=20, context=context) as server:
            server.login(sender, password)
            server.sendmail(sender, [recipient], msg.as_string())
    else:
        with smtplib.SMTP(host, port, timeout=20) as server:
            server.starttls(context=context)
            server.login(sender, password)
            server.sendmail(sender, [recipient], msg.as_string())


def _load_local_state() -> dict:
    if not STATE_PATH.exists():
        return {}
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_local_state(state_doc: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state_doc, indent=2), encoding="utf-8")


def run_once(dry_run: bool = False) -> int:
    """Collect one live snapshot, write preview HTML, and send SMTP email immediately."""
    log = setup_logger()
    cfg = load_env_config()
    smtp_settings = resolve_smtp_settings(cfg)
    snapshot = collect_telemetry(base_url=str(smtp_settings["base_url"]))
    subject, text_body, html_body = build_report(snapshot)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    preview_path = LOG_DIR / "latest_progress_report.html"
    preview_path.write_text(html_body, encoding="utf-8")

    if dry_run:
        log.info("Dry run saved report preview: %s (%s)", subject, preview_path)
        print(f"Dry run OK: '{subject}' saved to {preview_path}")
        return 0

    try:
        send_smtp_email(
            smtp_settings,
            subject,
            text_body,
            html_body,
            inline_images=render_inline_images(snapshot),
        )
    except Exception as exc:
        log.error("Failed to send report '%s': %s", subject, exc)
        print(f"Email send failed: {exc}", file=sys.stderr)
        return 1

    now_ts = time.time()
    gist_id = str(smtp_settings["gist_id"])
    gh_token = str(smtp_settings["gh_token"])
    state_doc = {
        "last_heartbeat_utc": now_ts if snapshot.get("online") else _load_local_state().get("last_heartbeat_utc", 0.0),
        "last_heartbeat_iso": snapshot.get("captured_at") or datetime.now().astimezone().isoformat(),
        "last_email_utc": now_ts,
        "last_email_source": "laptop",
        "snapshot": snapshot,
    }
    _save_local_state(state_doc)
    if gist_id and gh_token:
        try:
            write_gist_state(gist_id, gh_token, state_doc)
        except Exception as exc:
            log.warning("Could not update heartbeat Gist: %s", exc)

    log.info("Sent email report '%s' to %s", subject, smtp_settings["recipient"])
    print(f"Sent email '{subject}' to {smtp_settings['recipient']}")
    return 0


def run_tick(dry_run: bool = False) -> int:
    """Push fresh telemetry to Gist (every 10 min) and send email if >= 28 min elapsed."""
    log = setup_logger()
    cfg = load_env_config()
    smtp_settings = resolve_smtp_settings(cfg)
    gist_id = str(smtp_settings["gist_id"])
    gh_token = str(smtp_settings["gh_token"])
    snapshot = collect_telemetry(base_url=str(smtp_settings["base_url"]))
    now_ts = time.time()

    prior = _load_local_state()
    if gist_id and gh_token:
        try:
            remote = read_gist_state(gist_id, gh_token)
            if float(remote.get("last_email_utc") or 0.0) > float(prior.get("last_email_utc") or 0.0):
                prior = remote
        except Exception as exc:
            log.warning("Gist read skipped during tick: %s", exc)

    last_email_ts = float(prior.get("last_email_utc") or 0.0)
    due_for_email = (now_ts - last_email_ts) >= LOCAL_EMAIL_INTERVAL_SEC

    if due_for_email and not dry_run:
        subject, text_body, html_body = build_report(snapshot)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "latest_progress_report.html").write_text(html_body, encoding="utf-8")
        try:
            send_smtp_email(
                smtp_settings,
                subject,
                text_body,
                html_body,
                inline_images=render_inline_images(snapshot),
            )
            last_email_ts = now_ts
            last_email_source = "laptop"
            log.info("Tick sent email report '%s' to %s", subject, smtp_settings["recipient"])
            print(f"Sent email '{subject}' to {smtp_settings['recipient']}")
        except Exception as exc:
            log.error("Tick email send failed: %s", exc)
            print(f"Email send failed: {exc}", file=sys.stderr)
            return 1
    else:
        last_email_source = str(prior.get("last_email_source") or "laptop")

    prev_snapshot = prior.get("snapshot") if isinstance(prior.get("snapshot"), dict) else {}
    effective_snapshot = snapshot if snapshot.get("online") else (prev_snapshot or snapshot)
    state_doc = {
        "last_heartbeat_utc": now_ts if snapshot.get("online") else float(prior.get("last_heartbeat_utc") or 0.0),
        "last_heartbeat_iso": (
            snapshot.get("captured_at")
            if snapshot.get("online")
            else str(prior.get("last_heartbeat_iso") or snapshot.get("captured_at"))
        ),
        "last_email_utc": last_email_ts,
        "last_email_source": last_email_source,
        "snapshot": effective_snapshot,
    }
    _save_local_state(state_doc)
    if gist_id and gh_token and not dry_run:
        try:
            write_gist_state(gist_id, gh_token, state_doc)
            log.info(
                "Tick synced heartbeat (online=%s, step=%s, email_age=%.1fm)",
                snapshot.get("online"),
                (snapshot.get("state") or {}).get("step"),
                (now_ts - last_email_ts) / 60.0 if last_email_ts else -1.0,
            )
        except Exception as exc:
            log.warning("Tick failed to update Gist: %s", exc)
            return 1
    return 0


def run_shutdown(dry_run: bool = False) -> int:
    """Sync final snapshot to Gist marked offline and send an immediate shutdown notice email."""
    log = setup_logger()
    cfg = load_env_config()
    smtp_settings = resolve_smtp_settings(cfg)
    gist_id = str(smtp_settings["gist_id"])
    gh_token = str(smtp_settings["gh_token"])
    now_ts = time.time()

    snapshot = collect_telemetry(base_url=str(smtp_settings["base_url"]), timeout=5.0)
    prior = _load_local_state()
    if not snapshot.get("state") and isinstance(prior.get("snapshot"), dict):
        snapshot = dict(prior["snapshot"])
    snapshot["online"] = False

    last_hb_ts = now_ts if snapshot.get("state") else float(prior.get("last_heartbeat_utc") or now_ts)
    hb_iso = (
        snapshot.get("captured_at")
        or datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    )
    state_doc = {
        "last_heartbeat_utc": last_hb_ts,
        "last_heartbeat_iso": hb_iso,
        "last_email_utc": float(prior.get("last_email_utc") or 0.0),
        "last_email_source": str(prior.get("last_email_source") or "laptop"),
        "shutdown_at_utc": now_ts,
        "snapshot": snapshot,
    }
    subject, text_body, html_body = build_cloud_report(state_doc, now_ts=now_ts)
    subject = subject.replace("Offline Alert - Laptop Closed", "Shutdown Alert - Laptop Stopped")

    if dry_run:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "latest_progress_report.html").write_text(html_body, encoding="utf-8")
        print(f"Shutdown dry run OK: '{subject}'")
        return 0

    try:
        send_smtp_email(
            smtp_settings,
            subject,
            text_body,
            html_body,
            inline_images=render_inline_images(snapshot, is_offline=True, age_min=0.0),
        )
        state_doc["last_email_utc"] = now_ts
        state_doc["last_email_source"] = "laptop-shutdown"
        log.info("Sent shutdown alert '%s' to %s", subject, smtp_settings["recipient"])
        print(f"Sent shutdown alert '{subject}' to {smtp_settings['recipient']}")
    except Exception as exc:
        log.warning("Shutdown email failed (still syncing Gist offline marker): %s", exc)

    _save_local_state(state_doc)
    if gist_id and gh_token:
        try:
            write_gist_state(gist_id, gh_token, state_doc)
            log.info("Shutdown synced offline Gist state cleanly.")
        except Exception as exc:
            log.warning("Shutdown failed to update Gist: %s", exc)
            return 1
    return 0


def run_cloud_check(dry_run: bool = False, force: bool = False) -> int:
    """Run in GitHub Actions: send report from cloud if laptop stopped emailing."""
    log = setup_logger()
    cfg = load_env_config()
    smtp_settings = resolve_smtp_settings(cfg)
    gist_id = str(smtp_settings["gist_id"])
    gh_token = str(smtp_settings["gh_token"])
    if not gist_id or not gh_token:
        print("Missing HEARTBEAT_GIST_ID or HEARTBEAT_GH_TOKEN.", file=sys.stderr)
        return 1

    gist_state = read_gist_state(gist_id, gh_token)
    now_ts = time.time()
    last_email_ts = float(gist_state.get("last_email_utc") or 0.0)
    email_age_sec = now_ts - last_email_ts

    if not force and last_email_ts > 0 and email_age_sec < CLOUD_DEDUP_SEC:
        msg = (
            f"Recent email already sent {email_age_sec / 60.0:.1f}m ago "
            f"by {gist_state.get('last_email_source', 'unknown')}; skipping duplicate."
        )
        log.info(msg)
        print(msg)
        return 0

    subject, text_body, html_body = build_cloud_report(gist_state, now_ts=now_ts)
    if dry_run:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "latest_progress_report.html").write_text(html_body, encoding="utf-8")
        print(f"Cloud dry run OK: '{subject}'")
        return 0

    snap_for_imgs = gist_state.get("snapshot") or {}
    last_hb_ts = float(gist_state.get("last_heartbeat_utc") or 0.0)
    age_min = (now_ts - last_hb_ts) / 60.0 if last_hb_ts > 0 else 9999.0
    is_offline = (not snap_for_imgs.get("online")) or (age_min >= HEARTBEAT_STALE_SEC / 60.0)
    send_smtp_email(
        smtp_settings,
        subject,
        text_body,
        html_body,
        inline_images=render_inline_images(snap_for_imgs, is_offline=is_offline, age_min=age_min),
    )
    updated = dict(gist_state)
    updated["last_email_utc"] = now_ts
    updated["last_email_source"] = "github-cloud"
    write_gist_state(gist_id, gh_token, updated)
    log.info(
        "Cloud check sent '%s' to %s (offline=%s, hb_age=%.1fm)",
        subject, smtp_settings["recipient"], is_offline, age_min,
    )
    print(
        f"Cloud check sent '{subject}' to {smtp_settings['recipient']} "
        f"(offline={is_offline}, hb_age={age_min:.1f}m)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Standalone WebNet v2 email progress reporter")
    parser.add_argument("--once", action="store_true", help="Send one report immediately and exit")
    parser.add_argument("--tick", action="store_true", help="Push heartbeat & send email every 28+ min")
    parser.add_argument("--shutdown", action="store_true", help="Sync offline state and send final shutdown notice")
    parser.add_argument("--cloud-check", action="store_true", help="Run cloud offline monitor check via Gist")
    parser.add_argument("--force", action="store_true", help="Force cloud email send even if recent")
    parser.add_argument("--dry-run", action="store_true", help="Write HTML preview without sending email")
    parser.add_argument("--daemon", action="store_true", help="Run continuously every --interval-min minutes")
    parser.add_argument("--interval-min", type=float, default=30.0, help="Interval in minutes for --daemon")
    args = parser.parse_args(argv)

    if args.cloud_check:
        return run_cloud_check(dry_run=args.dry_run, force=args.force)
    if args.shutdown:
        return run_shutdown(dry_run=args.dry_run)
    if args.tick:
        return run_tick(dry_run=args.dry_run)
    if args.daemon:
        interval_sec = max(60.0, args.interval_min * 60.0)
        while True:
            run_once(dry_run=args.dry_run)
            time.sleep(interval_sec)

    return run_once(dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
