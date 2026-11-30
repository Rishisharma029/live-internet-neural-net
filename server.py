"""FastAPI localhost server streaming live PyTorch training and web-crawling telemetry."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from brain import AutonomousWebCrawler, LiveTrainer, WebCorpus

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

corpus = WebCorpus(max_docs=75)
crawler = AutonomousWebCrawler(corpus)
trainer = LiveTrainer(corpus=corpus, crawler=crawler)

clients: set[WebSocket] = set()
crawl_wake = asyncio.Event()


class ControlRequest(BaseModel):
    action: str
    value: Any = None


class CrawlRequest(BaseModel):
    query: str


class PredictRequest(BaseModel):
    prompt: str
    temperature: float = 0.8
    max_new_tokens: int = 120


async def _crawl_loop() -> None:
    """Continuously pull live pages from the internet into the training corpus."""
    # Bootstrap first two pages rapidly so training starts within ~1 second
    for _ in range(2):
        await crawler.fetch_one()
        await asyncio.sleep(0.1)

    while True:
        try:
            has_priority = bool(crawler.priority_targets)
            if crawler.auto_crawl or has_priority or corpus.total_pages_crawled == 0:
                await crawler.fetch_one()

            if crawler.priority_targets:
                await asyncio.sleep(0.35)
                continue

            crawl_wake.clear()
            try:
                await asyncio.wait_for(crawl_wake.wait(), timeout=4.5)
            except TimeoutError:
                pass
        except asyncio.CancelledError:
            break
        except Exception:
            await asyncio.sleep(2.0)


def _status_payload() -> dict:
    """Fallback telemetry payload while the first webpage is still downloading."""
    tel = trainer.latest_telemetry
    if tel is not None:
        return tel
    return {
        "type": "telemetry",
        "running": trainer.running,
        "speed_mode": trainer.speed_mode,
        "lr": trainer.lr,
        "step": trainer.step,
        "tokens_seen": trainer.tokens_seen,
        "step_ms": 0.0,
        "loss": 4.585,
        "ema_loss": 4.585,
        "initial_loss": 4.585,
        "perplexity": 98.0,
        "acc": 0.0,
        "ema_acc": 0.0,
        "param_count": sum(p.numel() for p in trainer.model.parameters()),
        "context_window": "",
        "input_tail": [],
        "target_char": "",
        "target_prob": 0.0,
        "top_preds": [],
        "nodes": {},
        "edges": {},
        "layer_stats": [],
        "attention": {},
        "loss_history": [],
        "active_doc": None,
        "crawler": {
            "auto_crawl": crawler.auto_crawl,
            "source_mode": crawler.source_mode,
            "status": crawler.current_status,
            "total_pages": corpus.total_pages_crawled,
            "total_chars": corpus.total_chars_crawled,
            "queue_size": len(crawler.priority_targets) + len(crawler.discovered_urls),
            "docs": corpus.snapshot_docs(18),
            "events": list(crawler.events)[:12],
        },
        "snapshots": [],
    }


async def _broadcast_loop() -> None:
    """Push live training frames over WebSocket without flooding slow clients."""
    last_sent_step = -1
    last_sent_events = -1
    while True:
        try:
            if clients:
                payload = _status_payload()
                step = payload.get("step", 0)
                ev_len = len(payload.get("crawler", {}).get("events", []))
                if step != last_sent_step or ev_len != last_sent_events or step == 0:
                    last_sent_step = step
                    last_sent_events = ev_len
                    dead: list[WebSocket] = []
                    for ws in list(clients):
                        try:
                            await ws.send_json(payload)
                        except Exception:
                            dead.append(ws)
                    for ws in dead:
                        clients.discard(ws)
            await asyncio.sleep(0.08)
        except asyncio.CancelledError:
            break


@asynccontextmanager
async def lifespan(_: FastAPI):
    trainer.start()
    crawl_task = asyncio.create_task(_crawl_loop())
    bcast_task = asyncio.create_task(_broadcast_loop())
    try:
        yield
    finally:
        crawl_task.cancel()
        bcast_task.cancel()
        trainer.stop()
        await crawler.close()


app = FastAPI(title="WebNet Live Trainer", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
async def get_state() -> dict:
    return _status_payload()


@app.post("/api/control")
async def control(req: ControlRequest) -> dict:
    act = req.action
    if act == "toggle_run":
        trainer.running = bool(req.value) if req.value is not None else not trainer.running
    elif act == "step":
        trainer.running = False
        trainer.trigger_single_step()
    elif act == "reset":
        trainer.reset_model()
    elif act == "speed" and req.value in ("step", "slow", "live", "turbo"):
        trainer.speed_mode = req.value
    elif act == "lr" and req.value is not None:
        trainer.set_lr(float(req.value))
    elif act == "auto_crawl":
        crawler.auto_crawl = bool(req.value)
        if crawler.auto_crawl:
            crawl_wake.set()
    elif act == "source_mode" and req.value in ("mixed", "wikipedia", "hackernews"):
        crawler.source_mode = req.value
    elif act == "fetch_now":
        crawl_wake.set()
    return {"ok": True, "state": _status_payload()}


@app.post("/api/crawl")
async def enqueue_crawl(req: CrawlRequest) -> dict:
    kind = crawler.enqueue_user_input(req.query)
    crawl_wake.set()
    return {"ok": kind not in ("empty", "blocked"), "kind": kind, "status": crawler.current_status}


@app.post("/api/predict")
async def predict(req: PredictRequest) -> dict:
    return await asyncio.to_thread(
        trainer.inspect_prompt, req.prompt, req.max_new_tokens, req.temperature
    )


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    clients.add(websocket)
    try:
        await websocket.send_json(_status_payload())
        while True:
            # Keep socket alive and allow lightweight client pings
            await websocket.receive_text()
    except WebSocketDisconnect:
        clients.discard(websocket)
    except Exception:
        clients.discard(websocket)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
