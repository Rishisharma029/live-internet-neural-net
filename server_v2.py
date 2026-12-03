"""server_v2.py — Advanced WebNet server: curated sources, v2 model, full telemetry."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from archive_db import KnowledgeArchive
from benchmark_eval import FixedBenchmarkSuite
from bpe_experiment import BPEExperimentEngine
from brain_v2 import InternetNetV2, LiveTrainerV2, WebCorpus
from code_eval import CodingBenchmarkSuite
from curated import CuratedCrawler
from gemini_bridge import GeminiWebNetAgent
from grok_trainer import GrokWebNetTrainer
from lora_engine import LiveLoRAEngine
from utility_suite import analyze_code, fast_complete, ingest_local_directory, neural_compress, score_text

BASE_DIR        = Path(__file__).resolve().parent
STATIC_DIR      = BASE_DIR / "static"
CKPT_PATH       = BASE_DIR / "checkpoints" / "webnet_v2.pt"
ARCHIVE_PATH    = BASE_DIR / "data" / "webnet_archive.db"
LORA_CKPT       = BASE_DIR / "checkpoints" / "smollm2_lora.pt"
BENCH_PATH      = BASE_DIR / "data" / "fixed_benchmark.json"
CODE_BENCH_PATH = BASE_DIR / "data" / "coding_benchmark.json"
BPE_TOK_PATH    = BASE_DIR / "data" / "bpe_4096.json"
BPE_CKPT_PATH   = BASE_DIR / "checkpoints" / "webnet_bpe_exp.pt"
ENV_PATH        = BASE_DIR / ".env"

archive    = KnowledgeArchive(ARCHIVE_PATH)
benchmark  = FixedBenchmarkSuite(BENCH_PATH)
code_bench = CodingBenchmarkSuite(CODE_BENCH_PATH)
corpus     = WebCorpus(max_docs=240)
corpus.set_archive(archive)
crawler   = CuratedCrawler(corpus)
trainer   = LiveTrainerV2(corpus=corpus, crawler=crawler, benchmark=benchmark)
trainer.set_checkpoint_path(CKPT_PATH)
lora_engine = LiveLoRAEngine(archive=archive, ckpt_path=LORA_CKPT)
bpe_exp   = BPEExperimentEngine(
    archive=archive, benchmark=benchmark, tok_path=BPE_TOK_PATH, ckpt_path=BPE_CKPT_PATH, vocab_size=4096
)

clients: set[WebSocket] = set()
crawl_wake = asyncio.Event()
_main_loop: asyncio.AbstractEventLoop | None = None
_archive_stats_cache = {"data": None, "pages": -1, "ts": 0.0}


def _wake_crawler_threadsafe() -> None:
    if _main_loop is not None and not _main_loop.is_closed():
        _main_loop.call_soon_threadsafe(crawl_wake.set)
    else:
        crawl_wake.set()


gemini_agent = GeminiWebNetAgent(
    trainer=trainer,
    archive=archive,
    crawler=crawler,
    benchmark=benchmark,
    bpe_exp=bpe_exp,
    crawl_wake_fn=_wake_crawler_threadsafe,
    env_path=ENV_PATH,
)

grok_trainer = GrokWebNetTrainer(
    trainer=trainer,
    archive=archive,
    crawler=crawler,
    benchmark=benchmark,
    bpe_exp=bpe_exp,
    lora_engine=lora_engine,
    crawl_wake_fn=_wake_crawler_threadsafe,
    env_path=ENV_PATH,
)


def _get_archive_stats() -> dict:
    import time
    now = time.time()
    pages = corpus.total_pages_crawled
    if _archive_stats_cache["data"] is None or _archive_stats_cache["pages"] != pages or (now - _archive_stats_cache["ts"]) > 8.0:
        _archive_stats_cache["data"] = archive.stats()
        _archive_stats_cache["pages"] = pages
        _archive_stats_cache["ts"] = now
    return _archive_stats_cache["data"]


class ControlRequest(BaseModel):
    action: str
    value: Any = None

class CrawlRequest(BaseModel):
    query: str

class PredictRequest(BaseModel):
    prompt: str
    temperature: float = 0.82
    top_p: float = 0.92
    top_k: int = 50
    rep_penalty: float = 1.18
    greedy: bool = False
    max_new_tokens: int = 140

class TextRequest(BaseModel):
    text: str

class LocalDirRequest(BaseModel):
    path: str
    max_files: int = 35

class CompleteRequest(BaseModel):
    prefix: str
    suffix: str = ""
    engine: str = "auto"
    max_chars: int = 48
    greedy: bool = True

class CodeAssistRequest(BaseModel):
    task: str = "generate"
    prompt: str
    code_context: str = ""
    tests_code: str = ""
    verify: bool = True
    learn_if_verified: bool = False

class CodeAnalyzeRequest(BaseModel):
    code: str
    tests_code: str = ""

class CodeBenchRunRequest(BaseModel):
    engine: str = "auto"

class LoRATrainRequest(BaseModel):
    steps: int = 6
    source: str | None = None

class AutoToggleRequest(BaseModel):
    enabled: bool

class RagRequest(BaseModel):
    query: str
    top_k: int = 3
    max_new_tokens: int = 110

class ArchiveRemoveRequest(BaseModel):
    doc_id: int | None = None
    url: str | None = None
    domain: str | None = None
    block_future: bool = True
    reason: str = "removed by user"

class PatternRequest(BaseModel):
    pattern: str

class BPERunRequest(BaseModel):
    steps: int = 35

class GeminiConfigRequest(BaseModel):
    api_key: str = ""
    model: str | None = None
    persist_env: bool = True

class GeminiAskRequest(BaseModel):
    prompt: str
    model: str | None = None

class GrokConfigRequest(BaseModel):
    api_key: str = ""
    api_id: str = ""
    model: str | None = None
    persist_env: bool = True

class GrokAskRequest(BaseModel):
    prompt: str = ""
    model: str | None = None


_REPLAY_SOURCES = {
    "Code & Tech": ("stackexchange", "github", "local"),
    "Literature": ("gutenberg",),
    "Science & AI": ("arxiv", "openalex", "europepmc"),
    "Encyclopedia": ("wikipedia", "news"),
}


def _rebalance_underrepresented_domains() -> None:
    """Replay high-quality archived docs whenever any domain falls below replay floor."""
    counts = corpus.domain_counts()
    alert = trainer.regression_alert or {}
    worst_dom = alert.get("worst_domain") if alert.get("active") else None
    for dom, sources in _REPLAY_SOURCES.items():
        floor = 32 if dom == worst_dom else 20
        if counts.get(dom, 0) < floor:
            rows = []
            for src in sources:
                rows.extend(archive.sample_training_texts(limit=3, source=src))
            if rows:
                corpus.replay_from_archive(rows[:4])


async def _crawl_loop() -> None:
    _rebalance_underrepresented_domains()
    # Seed the corpus rapidly on fresh start before training begins
    seed_needed = max(0, 3 - len(corpus.docs))
    for _ in range(seed_needed):
        try:
            await crawler.fetch_one()
        except Exception:
            pass
        await asyncio.sleep(0.2)

    cycle = 0
    while True:
        try:
            cycle += 1
            if cycle % 6 == 0:
                await asyncio.to_thread(_rebalance_underrepresented_domains)
            has_prio = bool(crawler.priority_targets)
            if crawler.auto_crawl or has_prio or corpus.total_pages_crawled == 0:
                await crawler.fetch_one()

            if crawler.priority_targets:
                await asyncio.sleep(0.3)
                continue

            # Fast multi-domain crawl cadence; RobotsWebCrawler enforces >=12s per domain strictly
            delay = 1.2 if len(corpus.docs) < 25 else (2.5 if len(corpus.docs) < 80 else 4.0)
            crawl_wake.clear()
            try:
                await asyncio.wait_for(crawl_wake.wait(), timeout=delay)
            except TimeoutError:
                pass
        except asyncio.CancelledError:
            break
        except Exception:
            await asyncio.sleep(3.0)


def _empty_telemetry() -> dict:
    return {
        "type": "telemetry", "version": 4,
        "seq": trainer.telemetry_seq, "phase": "idle",
        "num_blocks": InternetNetV2.L,
        "vis_stride": 6,
        "node_order": ["emb"] + [k for bi in range(1, InternetNetV2.L + 1) for k in (f"attn{bi}", f"mlp{bi}")],
        "phase_ms": {"forward": 0.0, "loss": 0.0, "backward": 0.0, "update": 0.0},
        "running": trainer.running, "speed_mode": trainer.speed_mode,
        "lr": trainer.lr, "lr_scale": trainer.lr_scale,
        "step": trainer.step, "tokens_seen": trainer.tokens_seen,
        "step_ms": trainer.last_step_ms, "tok_per_sec": trainer.ema_tok_s,
        "loss": trainer.ema_loss or 4.585,
        "ema_loss": trainer.ema_loss or 4.585,
        "bpc": round((trainer.ema_loss or 4.585) / 0.693147, 3),
        "val_loss": trainer.val_loss, "best_val_loss": trainer.best_val_loss,
        "val_metrics": trainer.val_metrics,
        "fixed_benchmark": trainer.fixed_benchmark,
        "regression_alert": trainer.regression_alert,
        "initial_loss": trainer.initial_loss or 4.585, "perplexity": 98.0,
        "acc": 0.0, "ema_acc": trainer.ema_acc,
        "grad_norm_raw": trainer.last_raw_grad_norm,
        "ema_grad_norm": trainer.ema_grad_norm,
        "clip_rate": trainer.clip_rate,
        "z_loss": trainer.last_z_loss,
        "max_logit": trainer.last_max_logit,
        "param_count": sum(p.numel() for p in trainer.model.parameters()),
        "arch": f"{InternetNetV2.D}d · {InternetNetV2.H}h · {InternetNetV2.L}L · ctx{InternetNetV2.CTX}",
        "context_window": "", "input_tail": [], "input_attn": [],
        "target_char": "", "target_prob": 0.0,
        "top_preds": [], "nodes": {}, "edges": {}, "layer_stats": [],
        "attention": {}, "logit_lens": [],
        "embedding_pca": trainer.model.compute_embedding_pca(),
        "checkpoint": {
            "last_saved_at": trainer.last_saved_at,
            "last_saved_step": trainer.last_saved_step,
            "best_val_loss": trainer.best_val_loss,
            "has_best": bool(trainer.best_checkpoint_path and trainer.best_checkpoint_path.exists()),
        },
        "loss_history": list(trainer.loss_history), "active_doc": None,
        "crawler": {
            "auto_crawl": crawler.auto_crawl, "source_mode": crawler.source_mode,
            "status": crawler.current_status,
            "total_pages": corpus.total_pages_crawled,
            "total_chars": corpus.total_chars_crawled,
            "rejected_quality": corpus.rejected_quality,
            "rejected_dup": corpus.rejected_dup,
            "active_docs": len(corpus.docs),
            "queue_size": 0, "docs": corpus.snapshot_docs(20), "events": list(crawler.events)[:18],
            "source_counts": crawler.source_counts,
            "enabled_sources": sorted(crawler.enabled_sources),
            "source_health": crawler.source_health,
            "robots_stats": crawler.robots_stats(),
        },
        "snapshots": list(trainer.snapshots)[:15],
    }


def _current_telemetry() -> dict:
    base = dict(trainer.latest_telemetry) if trainer.latest_telemetry else _empty_telemetry()
    base["lora"] = lora_engine.state_summary()
    base["archive_stats"] = _get_archive_stats()
    base["fixed_benchmark"] = trainer.fixed_benchmark
    base["regression_alert"] = trainer.regression_alert
    base["code_benchmark"] = code_bench.state_summary()
    base["bpe_experiment"] = bpe_exp.state_summary()
    base["domain_boosts"] = dict(corpus._domain_boosts)
    base["gemini"] = gemini_agent.state_summary()
    base["grok"] = grok_trainer.state_summary()
    return base


async def _broadcast_loop() -> None:
    last_sig = None
    while True:
        try:
            if clients:
                payload = _current_telemetry()
                cr = payload.get("crawler", {})
                l_state = lora_engine.state_summary()
                a_stats = _get_archive_stats()
                r_stats = crawler.robots_stats()
                sig = (
                    payload.get("seq", 0),
                    trainer.step,
                    trainer.running,
                    trainer.speed_mode,
                    trainer.lr_scale,
                    trainer.val_loss,
                    trainer.last_saved_step,
                    cr.get("total_pages", 0),
                    cr.get("status", ""),
                    tuple(sorted(crawler.enabled_sources)),
                    l_state.get("status"),
                    l_state.get("step"),
                    l_state.get("auto_train"),
                    a_stats.get("total_docs", 0),
                    r_stats.get("robots_allowed", 0),
                    r_stats.get("robots_blocked", 0),
                    r_stats.get("sitemaps_parsed", 0),
                    bpe_exp.status,
                    bpe_exp.step,
                    (trainer.fixed_benchmark or {}).get("step"),
                    grok_trainer.status,
                    grok_trainer.cycles_completed,
                    grok_trainer.lessons_injected,
                )
                if sig != last_sig:
                    last_sig = sig
                    # Keep live status synced when paused or toggled
                    payload["running"] = trainer.running
                    payload["speed_mode"] = trainer.speed_mode
                    payload["lr_scale"] = round(trainer.lr_scale, 2)
                    payload["val_loss"] = trainer.val_loss
                    payload["best_val_loss"] = trainer.best_val_loss
                    payload["val_metrics"] = trainer.val_metrics
                    payload["lora"] = l_state
                    payload["archive_stats"] = a_stats
                    payload["fixed_benchmark"] = trainer.fixed_benchmark
                    payload["regression_alert"] = trainer.regression_alert
                    payload["code_benchmark"] = code_bench.state_summary()
                    payload["bpe_experiment"] = bpe_exp.state_summary()
                    payload["gemini"] = gemini_agent.state_summary()
                    payload["grok"] = grok_trainer.state_summary()
                    if isinstance(payload.get("crawler"), dict):
                        payload["crawler"]["enabled_sources"] = sorted(crawler.enabled_sources)
                        payload["crawler"]["source_health"] = crawler.source_health
                        payload["crawler"]["robots_stats"] = crawler.robots_stats()
                    dead: list[WebSocket] = []
                    for ws in list(clients):
                        try:
                            await ws.send_json(payload)
                        except Exception:
                            dead.append(ws)
                    for ws in dead:
                        clients.discard(ws)
            await asyncio.sleep(0.06)
        except asyncio.CancelledError:
            break
        except Exception:
            await asyncio.sleep(0.2)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _main_loop
    _main_loop = asyncio.get_running_loop()
    trainer.load_checkpoint()
    await asyncio.to_thread(archive.backfill_from_docs, list(corpus.docs))
    trainer.start()
    lora_engine.start_background_loop()
    if lora_engine.has_local_cache():
        lora_engine.load_async()
    bpe_exp.start_background_loop(trainer)
    grok_trainer.start_background_loop()
    if len(corpus.docs) > 0 and trainer.val_metrics is None:
        trainer._trigger_eval_async()
    ct = asyncio.create_task(_crawl_loop())
    bt = asyncio.create_task(_broadcast_loop())
    try:
        yield
    finally:
        ct.cancel()
        bt.cancel()
        grok_trainer.stop()
        bpe_exp.stop()
        lora_engine.stop()
        trainer.stop()
        try:
            trainer.save_checkpoint()
        except Exception:
            pass
        archive.close()
        await crawler.close()


app = FastAPI(title="WebNet v2 — Advanced Live Trainer", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/api/state")
async def get_state():
    return _current_telemetry()


@app.post("/api/control")
async def control(req: ControlRequest):
    act = req.action
    if act == "toggle_run":
        trainer.running = bool(req.value) if req.value is not None else not trainer.running
    elif act == "step":
        trainer.running = False
        trainer.trigger_single_step()
    elif act == "reset":
        trainer.reset_model()
        corpus.clear()
        for k in crawler.source_counts:
            crawler.source_counts[k] = 0
        crawl_wake.set()
    elif act == "speed" and req.value in ("step", "slow", "live", "turbo"):
        trainer.speed_mode = req.value
    elif act == "lr" and req.value is not None:
        trainer.set_lr_manual(float(req.value))
    elif act == "lr_scale" and req.value is not None:
        trainer.set_lr_scale(float(req.value))
    elif act == "toggle_source" and req.value is not None:
        crawler.toggle_source(str(req.value))
    elif act == "save_checkpoint":
        ok = await asyncio.to_thread(trainer.save_checkpoint)
        return {"ok": ok, "state": _current_telemetry()}
    elif act == "auto_crawl":
        crawler.auto_crawl = bool(req.value)
        if crawler.auto_crawl:
            crawl_wake.set()
    elif act == "fetch_now":
        crawl_wake.set()
    elif act == "reset_crawl_run":
        crawler.reset_run_counter()
        crawl_wake.set()
    st = _current_telemetry()
    st["lr_scale"] = round(trainer.lr_scale, 2)
    st["lr"] = round(trainer.lr, 7)
    return {"ok": True, "state": st}


@app.post("/api/checkpoint/save")
async def save_ckpt_endpoint():
    ok = await asyncio.to_thread(trainer.save_checkpoint)
    return {"ok": ok, "step": trainer.step, "best_val_loss": trainer.best_val_loss}


# ── Utility 1: Anomaly / Perplexity Scorer + Exact Neural Arithmetic Codec ────

@app.post("/api/score")
async def score_endpoint(req: TextRequest):
    return await asyncio.to_thread(score_text, trainer, req.text)


@app.post("/api/compress")
async def compress_endpoint(req: TextRequest):
    return await asyncio.to_thread(neural_compress, trainer, req.text)


# ── Utility 2: Live LoRA Adapter (SmolLM2-135M-Instruct) & Curated RAG ────────

@app.get("/api/lora/state")
async def lora_state_endpoint():
    return lora_engine.state_summary()


@app.post("/api/lora/load")
async def lora_load_endpoint():
    return lora_engine.load_async()


@app.post("/api/lora/train")
async def lora_train_endpoint(req: LoRATrainRequest):
    return lora_engine.train_n_steps_async(req.steps, req.source)


@app.post("/api/lora/auto")
async def lora_auto_endpoint(req: AutoToggleRequest):
    lora_engine.auto_train = bool(req.enabled)
    return {"ok": True, "state": lora_engine.state_summary()}


@app.post("/api/rag/ask")
async def rag_ask_endpoint(req: RagRequest):
    return await asyncio.to_thread(lora_engine.answer_rag, req.query, req.top_k, req.max_new_tokens)


# ── Utility 3: Permanent SQLite FTS5 Knowledge Archive & Digest Radar ─────────

@app.get("/api/archive/stats")
async def archive_stats_endpoint():
    return await asyncio.to_thread(_get_archive_stats)


@app.get("/api/archive/search")
async def archive_search_endpoint(q: str = "", limit: int = 8, source: str = ""):
    return await asyncio.to_thread(archive.search, q, limit, source or None)


@app.get("/api/archive/digest")
async def archive_digest_endpoint(topic: str = "", limit: int = 40):
    return await asyncio.to_thread(archive.build_digest, topic, limit)


@app.post("/api/archive/remove")
async def archive_remove_endpoint(req: ArchiveRemoveRequest):
    res = await asyncio.to_thread(
        archive.remove_source, req.doc_id, req.url, req.domain, req.block_future, req.reason
    )
    if not res.get("ok"):
        return res
    corpus_removed = 0
    frontier_removed = 0
    if req.domain:
        corpus_removed += corpus.remove_source(domain=req.domain)
        frontier_removed += crawler.robots.remove_from_frontier(domain=req.domain)
    for u in res.get("removed_urls") or ([req.url] if req.url else []):
        corpus_removed += corpus.remove_source(url=u)
        frontier_removed += crawler.robots.remove_from_frontier(url=u)
    _archive_stats_cache["ts"] = 0.0
    return {**res, "corpus_removed": corpus_removed, "frontier_removed": frontier_removed}


@app.get("/api/archive/blocked")
async def archive_blocked_endpoint():
    return await asyncio.to_thread(archive.list_blocked)


@app.post("/api/archive/unblock")
async def archive_unblock_endpoint(req: PatternRequest):
    ok = await asyncio.to_thread(archive.unblock_source, req.pattern)
    return {"ok": ok}


# ── Fixed Benchmark & Regression Evaluation ─────────────────────────────────

@app.get("/api/benchmark")
async def benchmark_get_endpoint():
    return {
        "latest": trainer.fixed_benchmark,
        "regression_alert": trainer.regression_alert,
        "history": benchmark.history,
        "domains": sorted({it["domain"] for it in benchmark.items}),
        "item_count": len(benchmark.items),
    }


@app.post("/api/benchmark/run")
async def benchmark_run_endpoint():
    def _eval():
        with trainer.lock:
            ema_snap = {n: t.clone() for n, t in trainer.ema.shadow.items()}
            step = trainer.step
        with trainer._eval_lock:
            for n, p in trainer._eval_model.named_parameters():
                if n in ema_snap:
                    p.data.copy_(ema_snap[n])
            from brain_v2 import encode
            res = benchmark.evaluate_char_model(trainer._eval_model, encode, trainer.ctx_len, step=step)
        if res is not None:
            trainer.fixed_benchmark = res
            trainer.regression_alert = res.get("regression", trainer.regression_alert)
        return res

    res = await asyncio.to_thread(_eval)
    return {"ok": res is not None, "latest": res, "regression_alert": trainer.regression_alert}


# ── Experimental BPE Model vs Char Baseline ─────────────────────────────────

@app.get("/api/experiment/bpe/state")
async def bpe_state_endpoint():
    return bpe_exp.state_summary()


@app.post("/api/experiment/bpe/run")
async def bpe_run_endpoint(req: BPERunRequest):
    return bpe_exp.run_comparison_async(trainer, train_steps=req.steps)


@app.post("/api/experiment/bpe/auto")
async def bpe_auto_endpoint(req: AutoToggleRequest):
    return bpe_exp.set_auto_train(req.enabled)


# ── Google Gemini × WebNet Neural Agent Bridge ──────────────────────────────

@app.get("/api/gemini/state")
async def gemini_state_endpoint():
    return gemini_agent.state_summary()


@app.post("/api/gemini/config")
async def gemini_config_endpoint(req: GeminiConfigRequest):
    return gemini_agent.set_api_key(req.api_key, req.model, req.persist_env)


@app.post("/api/gemini/ask")
async def gemini_ask_endpoint(req: GeminiAskRequest):
    return await asyncio.to_thread(gemini_agent.ask, req.prompt, req.model)


# ── xAI Grok Autonomous Training Controller ─────────────────────────────────

@app.get("/api/grok/state")
async def grok_state_endpoint():
    return grok_trainer.state_summary()


@app.post("/api/grok/config")
async def grok_config_endpoint(req: GrokConfigRequest):
    return grok_trainer.set_credentials(req.api_key, req.api_id, req.model, req.persist_env)


@app.post("/api/grok/auto")
async def grok_auto_endpoint(req: AutoToggleRequest):
    return grok_trainer.set_auto_train(req.enabled)


@app.post("/api/grok/train")
async def grok_train_endpoint(req: GrokAskRequest):
    return await asyncio.to_thread(grok_trainer.run_training_cycle, req.model)


@app.post("/api/grok/ask")
async def grok_ask_endpoint(req: GrokAskRequest):
    return await asyncio.to_thread(grok_trainer.run_chat_or_train, req.prompt, req.model)


# ── Utility 4: Local Notes/Codebase Indexer & Private Ghost Autocomplete ───────

@app.post("/api/local/ingest")
async def local_ingest_endpoint(req: LocalDirRequest):
    target = str(BASE_DIR) if req.path.strip() in (".", "./") else req.path
    return await asyncio.to_thread(ingest_local_directory, corpus, crawler, target, req.max_files)


@app.get("/api/code/benchmark")
async def code_benchmark_get_endpoint():
    return code_bench.state_summary()


@app.post("/api/code/benchmark/run")
async def code_benchmark_run_endpoint(req: CodeBenchRunRequest):
    eng = (req.engine or "auto").lower().strip()
    if eng == "lora" or (eng == "auto" and lora_engine.status == "ready"):
        return code_bench.run_async(
            lora_engine.generate_code_solution,
            engine_name=f"SmolLM2-135M+LoRA (step {lora_engine.step})",
            step=lora_engine.step,
        )
    if eng == "bpe" and bpe_exp.model is not None and bpe_exp.tokenizer is not None:
        return code_bench.run_async(
            lambda p: bpe_exp.complete_code(p, max_new_tokens=64),
            engine_name=f"ExperimentalBPENet-{bpe_exp.vocab_size} (step {bpe_exp.step})",
            step=bpe_exp.step,
        )

    def _char_gen(p: str) -> str:
        res = fast_complete(trainer, p, max_chars=96, greedy=True)
        return str(res.get("completion") or "")

    return code_bench.run_async(
        _char_gen,
        engine_name=f"InternetNetV2-char (step {trainer.step})",
        step=trainer.step,
    )


@app.post("/api/code/assist")
async def code_assist_endpoint(req: CodeAssistRequest):
    return await asyncio.to_thread(
        lora_engine.code_assist,
        req.task,
        req.prompt,
        req.code_context,
        req.tests_code,
        req.verify,
        req.learn_if_verified,
    )


@app.post("/api/code/analyze")
async def code_analyze_endpoint(req: CodeAnalyzeRequest):
    return await asyncio.to_thread(analyze_code, trainer, req.code, req.tests_code)


@app.post("/api/complete")
async def complete_endpoint(req: CompleteRequest):
    eng = (req.engine or "auto").lower().strip()
    use_lora = (eng == "lora") or (eng == "auto" and lora_engine.status == "ready")
    if use_lora and lora_engine.status == "ready":
        return await asyncio.to_thread(lora_engine.smart_complete, req.prefix)
    if eng == "bpe" or (eng == "auto" and bpe_exp.model is not None and req.suffix.strip()):
        def _bpe_comp():
            import time as _t
            t0 = _t.perf_counter()
            out = bpe_exp.complete_code(req.prefix, suffix=req.suffix, max_new_tokens=max(8, req.max_chars // 2))
            return {
                "ok": True,
                "completion": out,
                "ms": round((_t.perf_counter() - t0) * 1000.0, 1),
                "step": bpe_exp.step,
                "engine": f"bpe-{bpe_exp.vocab_size} (s{bpe_exp.step})",
            }
        return await asyncio.to_thread(_bpe_comp)
    return await asyncio.to_thread(fast_complete, trainer, req.prefix, req.max_chars, req.greedy)


@app.get("/api/crawler/robots")
async def robots_crawler_endpoint():
    r = crawler.robots
    now = __import__("time").time()
    cached = [
        {
            "origin": k,
            "status": v.status,
            "allow_all": v.allow_all,
            "disallow_all": v.disallow_all,
            "crawl_delay": v.crawl_delay,
            "sitemaps": v.sitemaps,
            "age_sec": int(now - v.fetched_at),
        }
        for k, v in list(r.robots_cache.items())[-25:]
    ]
    return {"stats": crawler.robots_stats(), "robots_cache": cached}


@app.post("/api/crawl")
async def enqueue_crawl(req: CrawlRequest):
    kind = crawler.enqueue_user_input(req.query)
    crawl_wake.set()
    return {"ok": kind not in ("empty", "blocked"), "kind": kind}


@app.post("/api/predict")
async def predict(req: PredictRequest):
    return await asyncio.to_thread(
        trainer.inspect_prompt,
        req.prompt,
        req.max_new_tokens,
        req.temperature,
        req.top_p,
        req.top_k,
        req.rep_penalty,
        req.greedy,
    )


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    clients.add(websocket)
    try:
        await websocket.send_json(_current_telemetry())
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        clients.discard(websocket)
    except Exception:
        clients.discard(websocket)


if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000, log_level="info")
