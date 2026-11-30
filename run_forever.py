"""run_forever.py — Persistent 24/7 watchdog supervisor for WebNet v2.

Runs server_v2.py with automatic crash recovery, rotating logs, and single-instance
PID tracking so the neural network continues training full-time in the background.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
PID_FILE = BASE_DIR / "webnet.pid"
CHILD_PID_FILE = BASE_DIR / "webnet_server.pid"

_stop_requested = False


def _setup_logger() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("webnet.supervisor")
    log.setLevel(logging.INFO)
    handler = RotatingFileHandler(
        LOG_DIR / "supervisor.log", maxBytes=2_000_000, backupCount=2, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    log.addHandler(handler)
    return log


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return None


def _handle_stop(_signum, _frame) -> None:
    global _stop_requested
    _stop_requested = True


def main() -> int:
    existing = _read_pid(PID_FILE)
    if existing and existing != os.getpid() and _is_pid_running(existing):
        return 0

    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    old_child = _read_pid(CHILD_PID_FILE)
    if old_child and _is_pid_running(old_child):
        try:
            os.kill(old_child, signal.SIGTERM)
            for _ in range(12):
                if not _is_pid_running(old_child):
                    break
                time.sleep(0.5)
        except OSError:
            pass

    log = _setup_logger()
    log.info("Supervisor started (PID %s)", os.getpid())

    python_exe = str(Path(sys.executable).with_name("python.exe"))
    if not Path(python_exe).exists():
        python_exe = sys.executable

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    backoff = 2.0

    try:
        while not _stop_requested:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            srv_log_path = LOG_DIR / "server.log"
            # Cap server log cleanly on restart if oversized (>10 MB)
            if srv_log_path.exists() and srv_log_path.stat().st_size > 10_000_000:
                backup = LOG_DIR / "server.log.old"
                if backup.exists():
                    backup.unlink()
                srv_log_path.replace(backup)

            with open(srv_log_path, "a", encoding="utf-8") as srv_log:
                proc = subprocess.Popen(
                    [python_exe, str(BASE_DIR / "server_v2.py")],
                    cwd=str(BASE_DIR),
                    stdout=srv_log,
                    stderr=subprocess.STDOUT,
                    creationflags=creationflags,
                )
                CHILD_PID_FILE.write_text(str(proc.pid), encoding="utf-8")
                log.info("Started server_v2.py (PID %s)", proc.pid)

                started_at = time.monotonic()
                while proc.poll() is None:
                    if _stop_requested:
                        log.info("Stopping server_v2.py (PID %s)...", proc.pid)
                        proc.terminate()
                        try:
                            proc.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        break
                    time.sleep(1.0)

                rc = proc.returncode
                if _stop_requested:
                    break

                uptime = time.monotonic() - started_at
                log.warning("server_v2.py exited with code %s after %.1fs; restarting in %.1fs", rc, uptime, backoff)
                backoff = 2.0 if uptime > 60 else min(30.0, backoff * 1.5)
                time.sleep(backoff)
    finally:
        for p in (CHILD_PID_FILE, PID_FILE):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        log.info("Supervisor stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
