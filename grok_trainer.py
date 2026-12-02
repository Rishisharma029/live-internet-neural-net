"""
grok_trainer.py — xAI Grok Autonomous Training Controller & Curriculum Teacher for WebNet v2.

Connects xAI's Grok API (https://api.x.ai/v1/chat/completions) directly to WebNet v2's
training loop, allowing Grok to:
  - Inspect live losses, domain-by-domain fixed benchmark scores, and regression alerts
  - Tune learning-rate scale (lr_scale) and training speed mode safely
  - Synthesize high-density targeted training lessons for WebNet's weakest domain
  - Dispatch real-internet robots.txt crawls on needed topics
  - Rebalance curated sources and trigger BPE / LoRA / FixedBenchmark verification steps
"""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import httpx

XAI_API_BASE = "https://api.x.ai/v1"
DEFAULT_GROK_MODEL = "grok-3-mini"
SUPPORTED_GROK_MODELS = [
    "grok-3-mini",
    "grok-3",
    "grok-4-0709",
]


def _load_dotenv_var(env_path: Path, key_names: tuple[str, ...]) -> str:
    if not env_path.exists():
        return ""
    try:
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k in key_names and v:
                return v
    except Exception:
        pass
    return ""


class GrokWebNetTrainer:
    """Autonomous xAI Grok controller & curriculum synthesizer for WebNet v2."""

    def __init__(
        self,
        trainer,
        archive,
        crawler,
        benchmark,
        bpe_exp,
        lora_engine,
        crawl_wake_fn,
        env_path: Path,
        model_name: str = DEFAULT_GROK_MODEL,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.trainer = trainer
        self.archive = archive
        self.crawler = crawler
        self.benchmark = benchmark
        self.bpe_exp = bpe_exp
        self.lora_engine = lora_engine
        self._crawl_wake = crawl_wake_fn
        self.env_path = env_path
        self.model_name = model_name
        self._transport = transport

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._auto_thread: threading.Thread | None = None

        self.auto_train = False
        self.status = "idle"  # idle | running | ready | needs_credits | error
        self.last_error = ""
        self.cycles_completed = 0
        self.lessons_injected = 0
        self.total_tool_calls = 0
        self.last_trace: list[dict] = []
        self.last_summary = ""
        self.last_cycle_at = 0.0

        self._api_key = ""
        self._api_id = ""
        self._key_source = "none"
        self._refresh_creds_locked()

    def _refresh_creds_locked(self) -> None:
        env_k = (os.environ.get("XAI_API_KEY") or "").strip()
        env_id = (os.environ.get("XAI_API_ID") or "").strip()
        file_k = _load_dotenv_var(self.env_path, ("XAI_API_KEY",))
        file_id = _load_dotenv_var(self.env_path, ("XAI_API_ID",))
        if env_k:
            self._api_key = env_k
            self._api_id = env_id or file_id
            self._key_source = "env"
        elif file_k:
            self._api_key = file_k
            self._api_id = file_id or env_id
            self._key_source = ".env"
        else:
            self._api_key = ""
            self._api_id = ""
            self._key_source = "none"

    def set_credentials(
        self,
        api_key: str = "",
        api_id: str = "",
        model: str | None = None,
        persist_env: bool = True,
    ) -> dict:
        with self._lock:
            if model and model.strip():
                self.model_name = model.strip()
            k = (api_key or "").strip()
            aid = (api_id or "").strip()
            if k:
                self._api_key = k
                os.environ["XAI_API_KEY"] = k
                self._key_source = ".env" if persist_env else "session"
                if self.status in ("needs_credits", "error"):
                    self.status = "idle"
                    self.last_error = ""
            if aid:
                self._api_id = aid
                os.environ["XAI_API_ID"] = aid
            if persist_env and (k or aid):
                try:
                    lines: list[str] = []
                    if self.env_path.exists():
                        lines = [
                            ln for ln in self.env_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                            if not ln.strip().startswith(("XAI_API_KEY=", "XAI_API_ID="))
                        ]
                    if self._api_id:
                        lines.append(f"XAI_API_ID={self._api_id}")
                    if self._api_key:
                        lines.append(f"XAI_API_KEY={self._api_key}")
                    self.env_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
                except Exception:
                    pass
            if not k and not aid:
                self._refresh_creds_locked()
        return self.state_summary()

    def set_auto_train(self, enabled: bool) -> dict:
        self.auto_train = bool(enabled)
        if self.auto_train:
            self.start_background_loop()
        return self.state_summary()

    def start_background_loop(self) -> None:
        if self._auto_thread is not None and self._auto_thread.is_alive():
            return
        self._stop_evt.clear()

        def _worker() -> None:
            while not self._stop_evt.is_set():
                if self.auto_train and self.status not in ("running", "needs_credits"):
                    res = self.run_training_cycle()
                    # Auto-pause loop if xAI credits/quota exhausted (402/403/429)
                    if not res.get("ok") and self.status == "needs_credits":
                        self.auto_train = False
                for _ in range(45):
                    if self._stop_evt.is_set():
                        return
                    time.sleep(1.0)

        self._auto_thread = threading.Thread(target=_worker, daemon=True)
        self._auto_thread.start()

    def stop(self) -> None:
        self._stop_evt.set()

    def state_summary(self) -> dict:
        with self._lock:
            if not self._api_key:
                self._refresh_creds_locked()
            return {
                "configured": bool(self._api_key),
                "has_api_id": bool(self._api_id),
                "source": self._key_source,
                "model": self.model_name,
                "supported_models": list(SUPPORTED_GROK_MODELS),
                "auto_train": self.auto_train,
                "status": self.status,
                "error": self.last_error,
                "cycles_completed": self.cycles_completed,
                "lessons_injected": self.lessons_injected,
                "total_tool_calls": self.total_tool_calls,
                "last_cycle_at": self.last_cycle_at,
                "last_summary": self.last_summary,
                "last_trace": list(self.last_trace[-10:]),
            }

    # ── OpenAI-compatible Tool Schemas & Handlers for xAI Grok ────────────────

    def _tool_schemas_and_handlers(self) -> tuple[list[dict], dict[str, Any]]:
        schemas = [
            {
                "type": "function",
                "function": {
                    "name": "get_webnet_diagnostics",
                    "description": "Get WebNet v2 live training step, losses, per-domain fixed benchmark scores, regression alert, corpus size, and learning rate.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "tune_hyperparams",
                    "description": "Safely adjust WebNet v2 learning rate scale (0.25..2.0) and speed mode ('slow'|'live'|'turbo').",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "lr_scale": {"type": "number", "description": "Cosine LR multiplier between 0.25 and 2.0"},
                            "speed_mode": {"type": "string", "description": "Training speed: slow, live, or turbo"},
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "inject_training_lesson",
                    "description": "Feed a high-density, accurate training passage (>= 350 chars) authored by Grok directly into WebNet's training corpus to improve the weakest domain.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "domain": {"type": "string", "description": "Target domain: Science & AI, Encyclopedia, Code & Tech, or Literature"},
                            "title": {"type": "string", "description": "Concise descriptive title"},
                            "content": {"type": "string", "description": "Clean high-signal instructional text (>= 350 chars)"},
                        },
                        "required": ["domain", "title", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "dispatch_web_crawl",
                    "description": "Queue a public URL or topic (Wiki+arXiv) in WebNet's robots.txt-compliant internet crawler.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string", "description": "Public URL or topic query"},
                        },
                        "required": ["target"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "evaluate_fixed_benchmark",
                    "description": "Evaluate InternetNetV2 EMA weights on the 16 locked unseen fixed benchmark passages across all 4 domains and return regression status.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_lora_or_bpe_steps",
                    "description": "Run auxiliary training steps on SmolLM2-135M LoRA (if loaded) or the ExperimentalBPENet (2048 BPE).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "bpe_steps": {"type": "integer", "description": "Steps for ExperimentalBPENet (0..40)"},
                            "lora_steps": {"type": "integer", "description": "Steps for SmolLM2 LoRA (0..10)"},
                        },
                        "required": [],
                    },
                },
            },
        ]

        def get_webnet_diagnostics() -> dict:
            tr = self.trainer
            return {
                "step": tr.step,
                "tokens_seen": tr.tokens_seen,
                "running": tr.running,
                "lr": round(tr.lr, 7),
                "lr_scale": tr.lr_scale,
                "speed_mode": tr.speed_mode,
                "ema_loss": round(float(tr.ema_loss), 4) if tr.ema_loss is not None else None,
                "ema_acc_pct": round(float(tr.ema_acc) * 100.0, 1),
                "val_loss": tr.val_loss,
                "best_val_loss": tr.best_val_loss,
                "fixed_benchmark": tr.fixed_benchmark,
                "regression_alert": tr.regression_alert,
                "corpus_docs": len(tr.corpus.docs),
                "source_counts": dict(getattr(self.crawler, "source_counts", {})),
            }

        def tune_hyperparams(lr_scale: float | None = None, speed_mode: str | None = None) -> dict:
            if lr_scale is not None:
                clamped = max(0.25, min(2.0, float(lr_scale)))
                self.trainer.set_lr_scale(clamped)
            if speed_mode in ("slow", "live", "turbo"):
                self.trainer.speed_mode = speed_mode
            self.trainer.running = True
            return {
                "ok": True,
                "lr_scale": self.trainer.lr_scale,
                "lr": round(self.trainer.lr, 7),
                "speed_mode": self.trainer.speed_mode,
            }

        def inject_training_lesson(domain: str, title: str, content: str) -> dict:
            body = (content or "").strip()
            if len(body) < 320:
                return {"ok": False, "error": "Lesson text too short (must pass >= 320 chars quality filter)."}
            ts = int(time.time() * 1000)
            url = f"https://grok-teacher.local/lesson/{ts}"
            today = datetime.date.today().isoformat()
            full_text = f"Title: {title.strip()}\nDomain: {domain.strip()}\n\n{body}"
            doc = self.trainer.corpus.add_document(
                url=url,
                title=f"[Grok] {title.strip()[:95]}",
                source="grok-teacher",
                raw_text=full_text,
                published_at=today,
                license_name="Synthetic xAI Grok Output (Local Training)",
            )
            if doc is None:
                return {"ok": False, "reason": "Rejected by quality/dedup filter"}
            if hasattr(self.crawler, "source_counts"):
                self.crawler.source_counts["grok-teacher"] = self.crawler.source_counts.get("grok-teacher", 0) + 1
            with self._lock:
                self.lessons_injected += 1
            return {"ok": True, "doc_id": doc.doc_id, "chars": len(doc.text), "quality": doc.quality, "is_val_only": doc.is_val_only}

        def dispatch_web_crawl(target: str) -> dict:
            kind = self.crawler.enqueue_user_input(target)
            if self._crawl_wake:
                self._crawl_wake()
            return {"queued": kind not in ("empty", "blocked"), "kind": kind, "target": target}

        def evaluate_fixed_benchmark() -> dict:
            from brain_v2 import encode
            with self.trainer.lock:
                ema_snap = {n: t.clone() for n, t in self.trainer.ema.shadow.items()}
                step = self.trainer.step
            with self.trainer._eval_lock:
                for n, p in self.trainer._eval_model.named_parameters():
                    if n in ema_snap:
                        p.data.copy_(ema_snap[n])
                res = self.benchmark.evaluate_char_model(
                    self.trainer._eval_model, encode, self.trainer.ctx_len, step=step
                )
            if res is not None:
                self.trainer.fixed_benchmark = res
                self.trainer.regression_alert = res.get("regression", self.trainer.regression_alert)
            return res or {"ok": False}

        def run_lora_or_bpe_steps(bpe_steps: int = 0, lora_steps: int = 0) -> dict:
            out: dict[str, Any] = {}
            if bpe_steps and int(bpe_steps) > 0:
                out["bpe"] = self.bpe_exp.run_comparison_async(
                    self.trainer, train_steps=max(1, min(40, int(bpe_steps)))
                )
            if lora_steps and int(lora_steps) > 0 and self.lora_engine is not None:
                out["lora"] = self.lora_engine.train_n_steps_async(max(1, min(10, int(lora_steps))))
            return out or {"ok": True, "note": "No auxiliary steps requested"}

        handlers = {
            "get_webnet_diagnostics": get_webnet_diagnostics,
            "tune_hyperparams": tune_hyperparams,
            "inject_training_lesson": inject_training_lesson,
            "dispatch_web_crawl": dispatch_web_crawl,
            "evaluate_fixed_benchmark": evaluate_fixed_benchmark,
            "run_lora_or_bpe_steps": run_lora_or_bpe_steps,
        }
        return schemas, handlers

    def run_chat_or_train(
        self,
        user_prompt: str,
        model: str | None = None,
        is_training_cycle: bool = False,
        max_turns: int = 6,
    ) -> dict:
        with self._lock:
            if not self._api_key:
                self._refresh_creds_locked()
            api_key = self._api_key
            use_model = (model or self.model_name or DEFAULT_GROK_MODEL).strip()
            self.status = "running"
            self.last_error = ""

        if not api_key and self._transport is None:
            with self._lock:
                self.status = "error"
                self.last_error = "XAI_API_KEY not set."
            return {"ok": False, "needs_key": True, "error": self.last_error}

        schemas, handlers = self._tool_schemas_and_handlers()
        sys_msg = (
            "You are xAI Grok acting as the autonomous Lead Training Controller for WebNet v2, a continuous "
            "self-training PyTorch Transformer (1.12M params, ctx768) + BPE comparator + LoRA + SQLite archive.\n"
            "Your job when asked to train or optimize WebNet:\n"
            "1. Inspect live diagnostics (`get_webnet_diagnostics` or `evaluate_fixed_benchmark`) first.\n"
            "2. Identify which fixed-benchmark domain (Science & AI, Encyclopedia, Code & Tech, Literature) has the highest loss/BPB or if a regression occurred.\n"
            "3. Actively improve training: inject 1-2 rich, factual, cleanly formatted curriculum lessons (>= 450 chars English prose/code) targeting weak areas via `inject_training_lesson`, dispatch `robots.txt` web topics via `dispatch_web_crawl`, and gently adjust `tune_hyperparams` if regression or plateau appears.\n"
            "Be concise and report only real observed metrics from your tool outputs."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_prompt},
        ]
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        trace: list[dict] = []
        t0 = time.perf_counter()

        try:
            client_kwargs: dict[str, Any] = {"timeout": 45.0}
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            with httpx.Client(**client_kwargs) as client:
                final_answer = ""
                for _turn in range(max_turns):
                    resp = client.post(
                        f"{XAI_API_BASE}/chat/completions",
                        headers=headers,
                        json={
                            "model": use_model,
                            "messages": messages,
                            "tools": schemas,
                            "tool_choice": "auto",
                            "temperature": 0.35,
                        },
                    )
                    if resp.status_code in (402, 403):
                        err_txt = resp.text[:320]
                        is_credits = "credit" in err_txt.lower() or "license" in err_txt.lower() or resp.status_code == 402
                        with self._lock:
                            self.status = "needs_credits" if is_credits else "error"
                            self.last_error = f"xAI HTTP {resp.status_code}: {err_txt}"
                        return {
                            "ok": False,
                            "status": self.status,
                            "needs_credits": is_credits,
                            "error": self.last_error,
                            "tool_trace": trace,
                        }
                    if resp.status_code >= 400:
                        err_txt = resp.text[:320]
                        with self._lock:
                            self.status = "error"
                            self.last_error = f"xAI HTTP {resp.status_code}: {err_txt}"
                        return {"ok": False, "status": "error", "error": self.last_error, "tool_trace": trace}

                    data = resp.json()
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    tool_calls = msg.get("tool_calls") or []
                    if not tool_calls:
                        final_answer = (msg.get("content") or "").strip()
                        break

                    messages.append(msg)
                    for tc in tool_calls:
                        fn_info = tc.get("function") or {}
                        fname = fn_info.get("name", "")
                        raw_args = fn_info.get("arguments") or "{}"
                        try:
                            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        except Exception:
                            args = {}
                        t_step = time.perf_counter()
                        handler = handlers.get(fname)
                        if handler is None:
                            out = {"error": f"Unknown tool: {fname}"}
                        else:
                            try:
                                out = handler(**args)
                            except Exception as exc:
                                out = {"error": str(exc)[:200]}
                        ms = round((time.perf_counter() - t_step) * 1000.0, 1)
                        trace.append({
                            "tool": fname,
                            "args": args,
                            "ms": ms,
                            "preview": json.dumps(out, default=str)[:220],
                        })
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.get("id", fname),
                            "content": json.dumps(out, default=str),
                        })

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            with self._lock:
                self.status = "ready"
                self.last_error = ""
                self.total_tool_calls += len(trace)
                self.last_trace = trace[-10:]
                self.last_summary = final_answer or "Cycle completed."
                if is_training_cycle:
                    self.cycles_completed += 1
                    self.last_cycle_at = time.time()

            return {
                "ok": True,
                "status": "ready",
                "model": use_model,
                "answer": self.last_summary,
                "tool_trace": trace,
                "ms": elapsed_ms,
                "state": self.state_summary(),
            }
        except Exception as exc:
            with self._lock:
                self.status = "error"
                self.last_error = str(exc)[:240]
            return {"ok": False, "status": "error", "error": self.last_error, "tool_trace": trace}

    def run_training_cycle(self, model: str | None = None) -> dict:
        prompt = (
            "Run one complete WebNet training optimization cycle now: "
            "1) Inspect live diagnostics (`get_webnet_diagnostics`). "
            "2) Check which domain is weakest or if there is a regression alert. "
            "3) Inject at least one high-signal curriculum lesson (>= 500 chars) targeting the weakest domain, "
            "queue a complementary live web crawl topic, and tune lr_scale if needed. "
            "Summarize exact changes made."
        )
        return self.run_chat_or_train(prompt, model=model, is_training_cycle=True)
