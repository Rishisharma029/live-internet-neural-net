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
from brain_v2 import InternetNetV2, LiveTrainerV2, WebCorpus
from curated import CuratedCrawler
from lora_engine import LiveLoRAEngine
from utility_suite import fast_complete, ingest_local_directory, neural_compress, score_text

BASE_DIR     = Path(__file__).resolve().parent
STATIC_DIR   = BASE_DIR / "static"
CKPT_PATH    = BASE_DIR / "checkpoints" / "webnet_v2.pt"
ARCHIVE_PATH = BASE_DIR / "data" / "webnet_archive.db"
LORA_CKPT    = BASE_DIR / "checkpoints" / "smollm2_lora.pt"

archive = KnowledgeArchive(ARCHIVE_PATH)
corpus  = WebCorpus(max_docs=120)
corpus.set_archive(archive)
crawler = CuratedCrawler(corpus)
trainer = LiveTrainerV2(corpus=corpus, crawler=crawler)
trainer.set_checkpoint_path(CKPT_PATH)
lora_engine = LiveLoRAEngine(archive=archive, ckpt_path=LORA_CKPT)

clients: set[WebSocket] = set()
crawl_wake = asyncio.Event()
_archive_stats_cache = {"data": None, "pages": -1, "ts": 0.0}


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
    engine: str = "auto"
    max_chars: int = 48
    greedy: bool = True

class LoRATrainRequest(BaseModel):
    steps: int = 6
    source: str | None = None

class AutoToggleRequest(BaseModel):
    enabled: bool

class RagRequest(BaseModel):
    query: str
    top_k: int = 3
    max_new_tokens: int = 110


async def _crawl_loop() -> None:
    # Seed the corpus rapidly on fresh start before training begins
    seed_needed = max(0, 3 - len(corpus.docs))
    for _ in range(seed_needed):
        try:
            await crawler.fetch_one()
        except Exception:
            pass
        await asyncio.sleep(0.2)

    while True:
        try:
            has_prio = bool(crawler.priority_targets)
            if crawler.auto_crawl or has_prio or corpus.total_pages_crawled == 0:
                await crawler.fetch_one()

            if crawler.priority_targets:
                await asyncio.sleep(0.3)
                continue

            # Sustainable 24/7 crawl cadence: fast initially, gentle once corpus is populated
            delay = 2.0 if len(corpus.docs) < 12 else (6.0 if len(corpus.docs) < 40 else 15.0)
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
    base = trainer.latest_telemetry if trainer.latest_telemetry else _empty_telemetry()
    base["lora"] = lora_engine.state_summary()
    base["archive_stats"] = _get_archive_stats()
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
    trainer.load_checkpoint()
    await asyncio.to_thread(archive.backfill_from_docs, list(corpus.docs))
    trainer.start()
    lora_engine.start_background_loop()
    if len(corpus.docs) > 0 and trainer.val_metrics is None:
        trainer._trigger_eval_async()
    ct = asyncio.create_task(_crawl_loop())
    bt = asyncio.create_task(_broadcast_loop())
    try:
        yield
    finally:
        ct.cancel()
        bt.cancel()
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


# ── Utility 4: Local Notes/Codebase Indexer & Private Ghost Autocomplete ───────

@app.post("/api/local/ingest")
async def local_ingest_endpoint(req: LocalDirRequest):
    target = str(BASE_DIR) if req.path.strip() in (".", "./") else req.path
    return await asyncio.to_thread(ingest_local_directory, corpus, crawler, target, req.max_files)


@app.post("/api/complete")
async def complete_endpoint(req: CompleteRequest):
    use_lora = (req.engine == "lora") or (req.engine == "auto" and lora_engine.status == "ready")
    if use_lora and lora_engine.status == "ready":
        return await asyncio.to_thread(lora_engine.smart_complete, req.prefix)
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
