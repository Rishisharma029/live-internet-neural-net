"""
gemini_bridge.py — Google Gemini API agent connected directly to WebNet v2's neural network.

Gives Google Gemini native Function Calling access to:
  1. get_webnet_status()            — Live step, losses, domain stats, robots.txt status
  2. webnet_predict_next(prompt)    — Run InternetNetV2 (1.12M EMA weights) forward pass + sampling
  3. webnet_score_anomalies(text)   — Cross-entropy anomaly/perplexity scoring with InternetNetV2
  4. webnet_compress_text(text)     — Lossless 32-bit arithmetic codec powered by InternetNetV2
  5. search_webnet_archive(query)   — Strict SQLite FTS5 + TF-IDF search with URL/date/license citations
  6. crawl_live_internet(target)    — Queue URL or topic in WebNet's robots.txt-enforced live crawler
  7. run_webnet_benchmark()         — Evaluate InternetNetV2 on the 16 unseen fixed benchmark passages
  8. get_bpe_comparison()           — Fetch BPE (2048) vs Char (98) fair Bits-Per-Byte benchmark results
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any

from utility_suite import neural_compress, score_text

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
SUPPORTED_GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.5-flash-lite",
]


def _load_dotenv_key(env_path: Path) -> str:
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
            if k in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v:
                return v
    except Exception:
        pass
    return ""


class GeminiWebNetAgent:
    """Connects Google Gemini models directly to WebNet v2 via tool calling."""

    def __init__(
        self,
        trainer,
        archive,
        crawler,
        benchmark,
        bpe_exp,
        crawl_wake_fn,
        env_path: Path,
        model_name: str = DEFAULT_GEMINI_MODEL,
        client_factory=None,
    ) -> None:
        self.trainer = trainer
        self.archive = archive
        self.crawler = crawler
        self.benchmark = benchmark
        self.bpe_exp = bpe_exp
        self._crawl_wake = crawl_wake_fn
        self.env_path = env_path
        self.model_name = model_name
        self._client_factory = client_factory
        self._lock = threading.Lock()
        self.last_trace: list[dict] = []
        self.total_queries = 0
        self.total_tool_calls = 0

        # Resolve initial key cleanly without exposing secret text
        self._api_key = ""
        self._key_source = "none"
        self._refresh_key_locked()

    def _refresh_key_locked(self) -> None:
        env_k = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        if env_k.strip():
            self._api_key = env_k.strip()
            self._key_source = "env"
            return
        file_k = _load_dotenv_key(self.env_path)
        if file_k:
            self._api_key = file_k
            self._key_source = ".env"
            return
        self._api_key = ""
        self._key_source = "none"

    def set_api_key(self, api_key: str, model: str | None = None, persist_env: bool = True) -> dict:
        key = (api_key or "").strip()
        with self._lock:
            if model and model.strip() in SUPPORTED_GEMINI_MODELS:
                self.model_name = model.strip()
            if key:
                self._api_key = key
                os.environ["GEMINI_API_KEY"] = key
                self._key_source = ".env" if persist_env else "session"
                if persist_env:
                    try:
                        existing_lines: list[str] = []
                        if self.env_path.exists():
                            existing_lines = [
                                ln for ln in self.env_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                                if not ln.strip().startswith(("GEMINI_API_KEY=", "GOOGLE_API_KEY="))
                            ]
                        existing_lines.append(f"GEMINI_API_KEY={key}")
                        self.env_path.write_text("\n".join(existing_lines).strip() + "\n", encoding="utf-8")
                    except Exception:
                        pass
            else:
                self._refresh_key_locked()
        return self.state_summary()

    def set_model(self, model: str) -> dict:
        with self._lock:
            if model and model.strip():
                self.model_name = model.strip()
        return self.state_summary()

    def state_summary(self) -> dict:
        with self._lock:
            if not self._api_key:
                self._refresh_key_locked()
            return {
                "configured": bool(self._api_key),
                "source": self._key_source,
                "model": self.model_name,
                "supported_models": list(SUPPORTED_GEMINI_MODELS),
                "total_queries": self.total_queries,
                "total_tool_calls": self.total_tool_calls,
                "last_trace": list(self.last_trace[-10:]),
            }

    # ── WebNet Neural Tools exposed to Google Gemini ──────────────────────────

    def _build_tools(self) -> tuple[list[Any], dict[str, Any]]:
        def get_webnet_status() -> dict:
            """Return live training metrics for WebNet v2: step count, train/val losses, fixed benchmark, regression alert, corpus size, and robots.txt crawler stats."""
            tr = self.trainer
            return {
                "step": tr.step,
                "tokens_seen": tr.tokens_seen,
                "running": tr.running,
                "ema_loss": round(float(tr.ema_loss), 4) if tr.ema_loss is not None else None,
                "ema_acc_pct": round(float(tr.ema_acc) * 100.0, 1),
                "val_loss": tr.val_loss,
                "best_val_loss": tr.best_val_loss,
                "val_domains": (tr.val_metrics or {}).get("domains", []),
                "fixed_benchmark": tr.fixed_benchmark,
                "regression_alert": tr.regression_alert,
                "active_docs": len(tr.corpus.docs),
                "total_pages_crawled": tr.corpus.total_pages_crawled,
                "robots_stats": self.crawler.robots_stats() if hasattr(self.crawler, "robots_stats") else {},
            }

        def webnet_predict_next(prompt: str, max_new_tokens: int = 80, temperature: float = 0.75) -> dict:
            """Run WebNet v2 (1.12M PyTorch Transformer EMA weights) on a text prefix to generate a continuation and inspect next-character probability distribution and entropy."""
            n_tok = max(8, min(160, int(max_new_tokens)))
            temp = max(0.05, min(2.0, float(temperature)))
            res = self.trainer.inspect_prompt(
                prompt=prompt,
                max_new_tokens=n_tok,
                temperature=temp,
                greedy=False,
            )
            return {
                "step": res.get("step"),
                "prompt": res.get("prompt"),
                "completion": res.get("completion"),
                "mean_prob_pct": res.get("mean_prob"),
                "mean_entropy_bits": res.get("mean_entropy"),
                "top_next_chars": (res.get("top_next") or [])[:5],
            }

        def webnet_score_anomalies(text: str) -> dict:
            """Use WebNet v2 EMA weights to score lines of text in bits-per-character and perplexity to detect corrupted, noisy, or out-of-distribution lines."""
            res = score_text(self.trainer, text[:4000])
            return res

        def webnet_compress_text(text: str) -> dict:
            """Run WebNet v2's lossless 32-bit neural arithmetic codec on text, comparing compressed bytes against raw ASCII and zlib-9 and verifying byte-exact roundtrip decode."""
            return neural_compress(self.trainer, text[:1500])

        def search_webnet_archive(query: str, source: str = "", limit: int = 4) -> dict:
            """Search WebNet's permanent SQLite FTS5 + TF-IDF archive for evidence, returning document titles, URLs, publication dates, retrieval times, licenses, and relevant snippets."""
            hits = self.archive.search(query, limit=max(1, min(8, int(limit))), source=source or None, strict=True)
            return {"count": len(hits), "hits": hits}

        def crawl_live_internet(url_or_topic: str) -> dict:
            """Ask WebNet's robots.txt-compliant crawler to queue a public URL or search Wikipedia and arXiv for a topic to learn new real-time information."""
            kind = self.crawler.enqueue_user_input(url_or_topic)
            if self._crawl_wake:
                self._crawl_wake()
            return {"queued": kind not in ("empty", "blocked"), "kind": kind, "query": url_or_topic}

        def run_webnet_benchmark() -> dict:
            """Evaluate WebNet v2's current EMA weights across the 16 locked unseen fixed benchmark passages in Science & AI, Encyclopedia, Code & Tech, and Literature."""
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
            return res or {"ok": False, "error": "Benchmark unavailable"}

        def get_bpe_comparison() -> dict:
            """Return the latest fair Bits-Per-Byte comparison between ExperimentalBPENet (2048 BPE) and InternetNetV2 (98-char)."""
            return self.bpe_exp.state_summary()

        fns = [
            get_webnet_status,
            webnet_predict_next,
            webnet_score_anomalies,
            webnet_compress_text,
            search_webnet_archive,
            crawl_live_internet,
            run_webnet_benchmark,
            get_bpe_comparison,
        ]
        fn_map = {fn.__name__: fn for fn in fns}
        return fns, fn_map

    def ask(self, prompt: str, model: str | None = None, max_turns: int = 5) -> dict:
        """Send a prompt to Google Gemini with WebNet v2 tools bound via real Function Calling."""
        q = (prompt or "").strip()
        if not q:
            return {"ok": False, "error": "Enter a question or instruction for Gemini."}

        with self._lock:
            if not self._api_key:
                self._refresh_key_locked()
            api_key = self._api_key
            use_model = (model or self.model_name or DEFAULT_GEMINI_MODEL).strip()

        if not api_key and self._client_factory is None:
            return {
                "ok": False,
                "needs_key": True,
                "error": (
                    "GEMINI_API_KEY is not set yet. Get a free API key from Google AI Studio "
                    "(https://aistudio.google.com/apikey) and paste it in the Gemini panel or .env file."
                ),
            }

        from google import genai
        from google.genai import types

        client = self._client_factory() if self._client_factory is not None else genai.Client(api_key=api_key)
        tools, fn_map = self._build_tools()

        system_instruction = (
            "You are the Google Gemini orchestrator connected directly to WebNet v2, a live self-training "
            "1.12M-parameter PyTorch Transformer + SQLite FTS5 knowledge archive + RFC 9309 robots.txt web crawler.\n"
            "You have real tools to inspect, evaluate, generate with, score anomalies with, compress with, "
            "search the archive of, and dispatch web crawls for our neural network.\n"
            "Always call the relevant WebNet tool(s) instead of guessing metrics, generations, or archive facts. "
            "Report exact numbers observed from the tools, and clearly distinguish WebNet's learned weights/outputs "
            "from archive facts (citing source URLs and dates when citing archive results)."
        )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=tools,
            temperature=0.3,
        )

        contents: list[Any] = [types.Content(role="user", parts=[types.Part.from_text(text=q)])]
        trace: list[dict] = []
        t_start = time.perf_counter()

        try:
            final_text = ""
            for _turn in range(max_turns):
                resp = client.models.generate_content(
                    model=use_model,
                    contents=contents,
                    config=config,
                )
                fcs = getattr(resp, "function_calls", None) or []
                if not fcs:
                    final_text = (getattr(resp, "text", None) or "").strip()
                    break

                # Append model's function-call turn cleanly
                if getattr(resp, "candidates", None) and resp.candidates[0].content:
                    contents.append(resp.candidates[0].content)

                resp_parts: list[Any] = []
                for fc in fcs:
                    fname = fc.name
                    fargs = dict(fc.args or {})
                    t0 = time.perf_counter()
                    fn = fn_map.get(fname)
                    if fn is None:
                        tool_out = {"error": f"Unknown tool: {fname}"}
                    else:
                        try:
                            tool_out = fn(**fargs)
                        except Exception as exc:
                            tool_out = {"error": str(exc)[:200]}
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    trace.append({
                        "tool": fname,
                        "args": fargs,
                        "ms": elapsed_ms,
                        "preview": json.dumps(tool_out, default=str)[:220],
                    })
                    resp_parts.append(
                        types.Part.from_function_response(
                            name=fname,
                            response={"result": tool_out},
                        )
                    )
                contents.append(types.Content(role="user", parts=resp_parts))

            total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
            with self._lock:
                self.total_queries += 1
                self.total_tool_calls += len(trace)
                self.last_trace = trace[-10:]

            return {
                "ok": True,
                "model": use_model,
                "answer": final_text or "(Gemini completed tool calls without additional text.)",
                "tool_trace": trace,
                "ms": total_ms,
            }
        except Exception as exc:
            return {
                "ok": False,
                "model": use_model,
                "error": f"Gemini API error: {str(exc)[:260]}",
                "tool_trace": trace,
            }
