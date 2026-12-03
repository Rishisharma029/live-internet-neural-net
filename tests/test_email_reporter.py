"""Tests for standalone and cloud email_reporter.py."""

from __future__ import annotations

from pathlib import Path
import smtplib
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import email_reporter as er  # noqa: E402


def test_load_env_and_resolve_settings(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nGMAIL_APP_PASSWORD="abcd efgh ijkl mnop"\nREPORT_TO_EMAIL=dest@example.com\nSMTP_PORT=587\n',
        encoding="utf-8",
    )
    for key in (
        "GMAIL_APP_PASSWORD",
        "SMTP_PASS",
        "SMTP_USER",
        "REPORT_FROM_EMAIL",
        "REPORT_TO_EMAIL",
        "SMTP_PORT",
        "HEARTBEAT_GIST_ID",
        "HEARTBEAT_GH_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)

    cfg = er.load_env_config(env_file)
    settings = er.resolve_smtp_settings(cfg)
    assert settings["password"] == "abcdefghijklmnop"
    assert settings["recipient"] == "dest@example.com"
    assert settings["sender"] == er.DEFAULT_EMAIL
    assert settings["port"] == 587


def test_build_report_online_escapes_and_formats():
    snap = {
        "online": True,
        "captured_at": "2026-12-02 20:15:00 +05:30",
        "state": {
            "running": True,
            "speed_mode": "live",
            "step": 69400,
            "tokens_seen": 88900000,
            "ema_loss": 1.4,
            "ema_acc": 60.5,
            "val_loss": 1.55,
            "best_val_loss": 1.1149,
            "val_metrics": {"val_bpc": 2.2, "val_ppl": 4.7, "val_acc": 56.0},
            "checkpoint": {"last_saved_step": 69346},
            "regression_alert": {"message": "Fixed <ok>"},
            "crawler": {"auto_crawl": True, "source_mode": "curated+robots"},
        },
        "archive": {
            "total_docs": 4970,
            "total_chars": 11355000,
            "avg_quality": 0.818,
            "db_kb": 21948.0,
            "by_source": [{"source": "arxiv", "count": 2160}],
        },
        "benchmark": {
            "latest": {
                "step": 69374,
                "bench_loss": 1.8269,
                "bench_bpb": 2.626,
                "bench_acc": 48.3,
                "domains": [
                    {
                        "domain": "Science & AI",
                        "loss": 1.5419,
                        "bpb": 2.226,
                        "ppl": 4.67,
                        "acc": 53.6,
                        "delta_vs_best": -0.0026,
                    },
                ],
            }
        },
        "robots": {
            "stats": {
                "robots_allowed": 4,
                "robots_blocked": 0,
                "pending_sitemaps": 3,
                "frontier_size": 10,
                "errors_429": 0,
                "errors_403": 0,
            }
        },
    }
    subject, text_body, html_body = er.build_report(snap)
    assert subject == "WebNet v2 Progress Report - Step 69400"
    assert "69,400" in html_body
    assert "Fixed &lt;ok&gt;" in html_body
    assert "Science &amp; AI" in html_body
    assert "4,970 docs" in text_body
    assert "Neural Network Mastery Breakdown (100% Scale)" in html_body
    assert "cid:loss_chart" in html_body
    assert "cid:domain_chart" in html_body
    assert "cid:pipeline_diagram" in html_body
    assert "Phase 1: Forward" in html_body
    assert "88.9%" in html_body  # 88.9M / 100M token milestone


def test_render_inline_images_produces_valid_pngs():
    snap = {
        "online": True,
        "state": {
            "step": 75000,
            "tokens_seen": 95_000_000,
            "initial_loss": 4.585,
            "ema_loss": 1.45,
            "val_loss": 1.60,
            "loss_history": [
                {"step": 74900, "loss": 1.8, "ema_loss": 1.6, "val_loss": 1.7},
                {"step": 74950, "loss": 1.2, "ema_loss": 1.5, "val_loss": 1.62},
                {"step": 75000, "loss": 1.5, "ema_loss": 1.45, "val_loss": 1.60},
            ],
            "crawler": {"robots_stats": {"stats": {"robots_allowed": 50, "frontier_size": 20}}},
        },
        "archive": {"total_docs": 6000},
        "benchmark": {
            "latest": {
                "bench_loss": 1.68,
                "bench_bpb": 2.41,
                "bench_acc": 50.5,
                "domains": [
                    {"domain": "Science & AI", "loss": 1.4, "acc": 56.0},
                    {"domain": "Code & Tech", "loss": 1.8, "acc": 49.0},
                ],
            }
        },
    }
    imgs = er.render_inline_images(snap)
    assert set(imgs.keys()) == {"pipeline_diagram", "loss_chart", "domain_chart"}
    for png_bytes in imgs.values():
        assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(png_bytes) > 500


def test_compute_training_percentages_bounds():
    pcts = er.compute_training_percentages({
        "state": {
            "initial_loss": 4.585,
            "ema_loss": 1.500,
            "val_loss": 1.600,
            "ema_acc": 58.0,
            "tokens_seen": 125_000_000,
            "val_metrics": {"val_acc": 55.0},
            "crawler": {"total_pages": 300, "rejected_quality": 50, "rejected_dup": 150},
        },
        "benchmark": {"latest": {"bench_loss": 1.750, "bench_acc": 49.5}},
        "robots": {"stats": {"pages_in_run": 250, "max_pages_per_run": 1000}},
    })
    assert pcts["milestone_tokens"] == 200_000_000
    assert pcts["token_milestone_pct"] == 62.5
    assert pcts["loss_reduction_pct"] == 67.3
    assert pcts["corpus_yield_pct"] == 60.0
    assert pcts["crawl_run_pct"] == 25.0
    assert pcts["overall_mastery_pct"] == 60.0
    assert er._read_seed_pool_count() >= 200


def test_build_report_offline():
    snap = {
        "online": False,
        "captured_at": "2026-12-02 20:15:00 +05:30",
        "base_url": "http://127.0.0.1:8000",
        "error": "connection refused",
    }
    subject, text_body, html_body = er.build_report(snap)
    assert "Offline" in subject
    assert "connection refused" in text_body
    assert "Server Offline" in html_body


def test_build_cloud_report_detects_stale_laptop():
    gist_state = {
        "last_heartbeat_utc": 1000.0,
        "last_heartbeat_iso": "2026-12-02 20:20:00 +05:30",
        "last_email_utc": 1000.0,
        "snapshot": {
            "online": True,
            "state": {"step": 69625, "tokens_seen": 89000000, "running": True, "crawler": {"auto_crawl": True}},
            "archive": {"total_docs": 4980, "total_chars": 11360000, "avg_quality": 0.818},
            "benchmark": {"latest": {"step": 69600, "bench_loss": 1.82, "bench_bpb": 2.61, "bench_acc": 48.5}},
            "robots": {"stats": {}},
        },
    }
    subject, text_body, html_body = er.build_cloud_report(gist_state, now_ts=1000.0 + 40 * 60)
    assert "Offline Alert - Laptop Closed (Last Step 69625)" in subject
    assert "OFFLINE" in text_body
    assert "40 minutes ago" in html_body
    assert "69,625" in html_body


def test_run_cloud_check_skips_when_recent_email_sent(monkeypatch):
    monkeypatch.setenv("HEARTBEAT_GIST_ID", "gist123")
    monkeypatch.setenv("HEARTBEAT_GH_TOKEN", "tok123")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "abcd1234abcd1234")
    now = 1_800_000_000.0
    monkeypatch.setattr(er.time, "time", lambda: now)
    monkeypatch.setattr(
        er,
        "read_gist_state",
        lambda gid, tok: {
            "last_email_utc": now - 600.0,
            "last_email_source": "laptop",
            "last_heartbeat_utc": now - 300.0,
            "snapshot": {"online": True},
        },
    )
    called = []
    monkeypatch.setattr(er, "send_smtp_email", lambda *a, **kw: called.append(a))
    rc = er.run_cloud_check(dry_run=False, force=False)
    assert rc == 0
    assert called == []


def test_send_smtp_email_uses_ssl_and_sends(monkeypatch):
    sent_calls = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=20, context=None):
            sent_calls.append(("init", host, port))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def login(self, user, password):
            sent_calls.append(("login", user, password))

        def sendmail(self, from_addr, to_addrs, msg_str):
            sent_calls.append(("sendmail", from_addr, to_addrs, "Subject: Test Subj" in msg_str))

    monkeypatch.setattr(smtplib, "SMTP_SSL", FakeSMTP)
    settings = {
        "host": "smtp.gmail.com",
        "port": 465,
        "sender": "sender@gmail.com",
        "recipient": "dest@gmail.com",
        "password": "secretpassword12",
    }
    er.send_smtp_email(settings, "Test Subj", "plain", "<b>html</b>")
    assert ("init", "smtp.gmail.com", 465) in sent_calls
    assert ("login", "sender@gmail.com", "secretpassword12") in sent_calls
    assert ("sendmail", "sender@gmail.com", ["dest@gmail.com"], True) in sent_calls


def test_gist_request_retries_on_transient_error(monkeypatch):
    import urllib.error

    attempts = {"n": 0}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"files": {"webnet_telemetry.json": {"content": "{\\"step\\": 42}"}}}'

    def fake_urlopen(req, timeout=12.0):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise urllib.error.URLError("temporary network blip")
        return FakeResp()

    monkeypatch.setattr(er.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(er.time, "sleep", lambda _sec: None)
    data = er.read_gist_state("gist123", "tok123")
    assert attempts["n"] == 3
    assert data == {"step": 42}


def test_run_shutdown_marks_offline_and_syncs_gist(tmp_path, monkeypatch):
    monkeypatch.setattr(er, "STATE_PATH", tmp_path / "reporter_state.json")
    monkeypatch.setattr(er, "LOG_DIR", tmp_path)
    monkeypatch.setenv("HEARTBEAT_GIST_ID", "gist123")
    monkeypatch.setenv("HEARTBEAT_GH_TOKEN", "tok123")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "abcd1234abcd1234")
    monkeypatch.setattr(
        er,
        "collect_telemetry",
        lambda base_url, timeout=5.0: {
            "online": True,
            "captured_at": "2026-12-03 16:30:00 IST",
            "state": {"step": 82500, "tokens_seen": 109000000, "ema_loss": 1.35, "ema_acc": 61.0},
            "archive": {"total_docs": 7800},
            "benchmark": {"latest": {"bench_loss": 1.67, "bench_bpb": 2.40, "bench_acc": 50.0}},
            "robots": {"stats": {}},
        },
    )
    sent = []
    synced = []
    monkeypatch.setattr(er, "send_smtp_email", lambda *a, **kw: sent.append(a[1]))
    monkeypatch.setattr(er, "write_gist_state", lambda gid, tok, doc: synced.append(doc))

    rc = er.run_shutdown(dry_run=False)
    assert rc == 0
    assert sent == ["WebNet v2 Shutdown Alert - Laptop Stopped (Last Step 82500)"]
    assert len(synced) == 1
    assert synced[0]["snapshot"]["online"] is False
    assert synced[0]["last_email_source"] == "laptop-shutdown"
