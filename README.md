# WebNet v2 — Live Self-Training Neural Network & Applied AI Observatory

> **100% real PyTorch continual learning on live open-internet streams (`WebNetBot/2.0` + 8 curated APIs) + fixed unseen benchmark & regression guardrails + experimental BPE BPB lab + pure-PyTorch LoRA + strict-attribution SQLite FTS5 RAG + Gemini/Grok bridges + always-on cloud shutdown email monitor — zero simulated telemetry.**

[![Python 3.14+](https://img.shields.io/badge/Python-3.14+-3776ab?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-2.13%2Bcpu-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket%20%2B%20REST-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Pytest](https://img.shields.io/badge/Tests-19%20Passing-4cc38a?style=flat-square)](#testing--verification)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](./LICENSE)

**WebNet v2** continuously ingests quality-scored, deduplicated documents from **8 curated knowledge APIs** and an **RFC 9309 `robots.txt`-compliant open-web crawler** seeded across **200 public URLs** (plus live Hacker News discovery and optional local text/code directories). It trains a **10-block / 21-hidden-layer causal Transformer (`96d · 4h · 10L · ctx768`, 1,117,344 parameters)** in real time on CPU, broadcasts live mechanistic interpretability telemetry (`23`-column network graph, `40` attention heads, Logit Lens depth predictions, and `2D SVD` embeddings) over WebSockets (`http://localhost:8000`), evaluates continuously against a **locked 16-passage unseen benchmark**, and runs autonomously 24/7 with Windows Task Scheduler + GitHub Actions cloud offline reporting.

---

## Table of Contents

1. [Observed Live Metrics (`docs/training_snapshot.json`)](#observed-live-metrics-docstraining_snapshotjson)
2. [End-to-End System Architecture](#end-to-end-system-architecture)
3. [Real-Time 4-Phase Training & Evaluation Loop](#real-time-4-phase-training--evaluation-loop)
4. [Security, Crawling & Attribution Pipeline](#security-crawling--attribution-pipeline)
5. [Evaluation Suite & Experimental BPE Comparison](#evaluation-suite--experimental-bpe-comparison)
6. [Standalone + Always-On Cloud Email Reporter](#standalone--always-on-cloud-email-reporter)
7. [Model, Bridges & Applied Workbench Internals](#model-bridges--applied-workbench-internals)
8. [Project File Map](#project-file-map)
9. [Quickstart & Configuration](#quickstart--configuration)
10. [Testing & Verification](#testing--verification)
11. [REST & WebSocket API Reference](#rest--websocket-api-reference)
12. [Process Log, Contributing & License](#process-log-contributing--license)

---

## Observed Live Metrics (`docs/training_snapshot.json`)

Measured from real CPU PyTorch checkpoints saved in [`docs/training_snapshot.json`](./docs/training_snapshot.json) at **Step `70,087`** (**`89,930,496`** tokens seen) and **SQLite FTS5 archive** (`5,163` documents, `12,119,341` characters, `avg_quality: 0.818`, `23,156.0 KB`):

| Metric | Untrained Baseline (`ln 98`) | Live Trained (`step 70,087`) | Notes |
|---|---|---|---|
| **Tokens Seen** | `0` | **`89,930,496`** | Real continual CPU training |
| **Train Cross-Entropy Loss** | `4.5835` | **`1.6360` (EMA)** | Normalized real-time training loss |
| **Held-Out Validation Loss** | `4.5835` | **`1.6348`** (`best: 1.1149`) | `219` strict non-overlapping val docs |
| **Validation BPC / Perplexity** | `6.613 bpc` / `97.9` | **`2.358 bpc`** / **`5.13`** | `54.2%` next-char validation accuracy |
| **Fixed Unseen Benchmark (`step 70,061`)** | `4.5835` | **`1.7350`** (`2.491 bpb`) | `16` locked unseen passages (`11,100` chars) |
| **Benchmark Accuracy & Status** | `~2.2%` | **`49.5%`** | **`Fixed benchmark healthy`** (`delta: -0.0042`) |

### Fixed Unseen Benchmark Breakdown by Domain (`16` Locked Passages @ Step `70,061`)

| Domain | Passages | Loss | BPC | BPB (UTF-8) | Perplexity | Next-Char Acc | Delta vs Best |
|---|---|---|---|---|---|---|---|
| **Science & AI** | `4` | `1.4545` | `2.098` | `2.100` | `4.28` | `55.4%` | `-0.0015` |
| **Encyclopedia** | `4` | `1.6174` | `2.333` | `2.338` | `5.04` | `51.2%` | `+0.0110` |
| **Code & Tech** | `4` | `1.8918` | `2.729` | `2.759` | `6.63` | `48.0%` | `-0.0028` |
| **Literature** | `4` | `1.9763` | `2.851` | `2.840` | `7.22` | `43.5%` | `-0.0040` |

---

## End-to-End System Architecture

```mermaid
flowchart LR
    subgraph Sources["Live Knowledge Sources (curated+robots)"]
        direction TB
        C1["8 Curated APIs: arXiv, OpenAlex, Europe PMC, Wikipedia, StackExchange, GitHub, Gutenberg, News"]
        C2["WebNetBot/2.0 Open-Web Crawler (200 Seed URLs, 44 Origins, Robots Sitemaps, HN Live)"]
        C3["Safe Local Files Indexer (utility_suite.py)"]
    end

    subgraph Guard["Security & Hygiene Pipeline"]
        direction TB
        G1["SSRF DNS/IP & Redirect Check (is_safe_public_url)"]
        G2["RFC 9309 robots.txt, Rate Limits, 429/403 Backoff & 1.5 MB Cap"]
        G3["Quality Filter + SHA-256 & 5-Word Jaccard Dedup + Blocklist Check"]
        G4["Benchmark Exclusion + Strict Train / Val Tail Isolation"]
        G1 --> G2 --> G3 --> G4
    end

    subgraph Memory["Dual Storage"]
        M1["Rolling Tensor Corpus (WebCorpus, ctx768 packing)"]
        M2["Permanent SQLite WAL + FTS5 Archive (data/webnet_archive.db)"]
    end

    subgraph Engines["PyTorch Models, Evals & AI Bridges"]
        direction TB
        E1["InternetNetV2 (96d · 4h · 10L · ctx768, 1.12M params) + EMA Shadow"]
        E2["FixedBenchmarkSuite (16 unseen docs) & ExperimentalBPENet (2048 BPE)"]
        E3["LiveLoRAEngine (SmolLM2-135M-Instruct + Pure-PyTorch LoRA & Cited RAG)"]
        E4["GeminiWebNetAgent & GrokWebNetTrainer (Live Tool Calling)"]
        E1 --> E2
    end

    subgraph Server["FastAPI + WebSocket (127.0.0.1 & ::1 : 8000)"]
        WS["/ws Real-Time Seq Telemetry"]
        API["REST API (Control, RAG, Benchmark, BPE, Archive, Gemini/Grok, Codec)"]
    end

    subgraph Ops["Autonomous Ops & Offline Cloud Monitor"]
        O1["run_forever.py Watchdog + WebNetLiveTrainer"]
        O2["email_reporter.py (--tick 10m -> Private Gist + 30m Gmail SMTP)"]
        O3["GitHub Actions (*/30 * * * * -> --cloud-check Offline Alert)"]
        O1 --> Server
        Server --> O2
        O2 --> O3
    end

    Sources --> Guard
    G4 --> M1
    G4 --> M2
    M1 --> E1
    M2 --> E3
    E1 --> WS
    E2 --> API
    E3 --> API
    E4 --> API
```

---

## Real-Time 4-Phase Training & Evaluation Loop

Every training step in `LiveTrainerV2` runs real PyTorch autograd backward passes and streams telemetry frames keyed by monotonic `seq` counters:

```mermaid
sequenceDiagram
    participant C as WebCorpus (CPU)
    participant T as InternetNetV2 (Train Thread)
    participant O as Decoupled AdamW + EMA
    participant E as Async Eval & Benchmark (_eval_model)
    participant B as Browser Workbench (/ws)

    C->>T: sample_batch(bs=2, ctx=768) from train-only docs
    T->>T: Phase 1 Forward (retain_grad on 21 layer taps, RoPE)
    T-->>B: Emit phase="forward" + OV & SwiGLU edge flow
    T->>T: Phase 2 Cross-Entropy + Z-Loss (1e-4 * logsumexp^2)
    T-->>B: Emit phase="loss" + Logit Lens (Emb -> B1..B10 -> Final)
    T->>T: Phase 3 loss.backward() real autograd gradients
    T-->>B: Emit phase="backward" + per-layer grad norms
    T->>O: Phase 4 clip_grad_norm_(1.25) -> AdamW -> EMA (decay=0.996)
    O-->>B: Emit phase="update" + dW/W + AdamW sqrt(v) + 2D SVD PCA (every 20 steps)
    E->>O: Every 25 steps: snapshot EMA shadow weights non-blockingly
    E->>C: Evaluate rolling 4-domain val tails + FixedBenchmarkSuite (16 locked docs)
    E-->>E: Update regression_alert & save webnet_v2_best.pt on new best val_loss
```

---

## Security, Crawling & Attribution Pipeline

All open-web acquisition passes through [`robots_crawler.py`](./robots_crawler.py) and [`archive_db.py`](./archive_db.py):

```mermaid
flowchart TD
    Q["200 Public Seed URLs + 44 Origins + Sitemaps + Live HN + User URLs"] --> S{"is_safe_public_url() & DNS Check"}
    S -- "Private/Loopback/Metadata IP or Unsafe Ext" --> R1["Block (SSRF Safe Reject)"]
    S -- "Public IP + Safe Scheme" --> RB["Fetch & Cache /robots.txt (256 KB max, 1h TTL, RFC 9309)"]
    RB -- "Disallow / Crawl-delay > 90s" --> R2["Respect Disallow / Skip Domain"]
    RB -- "Allowed" --> RL["Enforce >= 12s Per-Domain Delay + Honest User-Agent (WebNetBot/2.0)"]
    RL --> HT["Stream HTML/XML (1.5 MB Page Cap, Redirect Hop Re-Validation, XXE & Gzip-Bomb Safe)"]
    HT -- "HTTP 429 / Repeated 403" --> BK["Exponential 429 Retry-After Backoff / 15m 403 Domain Pause"]
    HT -- "200 OK Clean Extract" --> AT["Store Attribution: url, title, domain, source, published_at, fetched_at, license, content_hash"]
    AT --> DB["SQLite FTS5 Archive (data/webnet_archive.db)"]
    RM["POST /api/archive/remove"] --> BL["Delete Doc + Purge WebCorpus Queue + Persist blocked_sources Tombstone"]
    BL -.-> DB
```

### Hardened Guarantees
- **SSRF & Redirect Safety (`is_safe_public_url`)**: Rejects `localhost`, cloud metadata IPs (`169.254.169.254`), private/link-local/loopback IPv4/IPv6 ranges before fetching, resolves DNS, and re-validates every HTTP redirect target.
- **Bounded Parsing**: Caps `robots.txt` at `256 KB`, sitemaps at `2.5 MB` (with compressed `.xml.gz` bomb protection and unsafe XML entity blocking), HTML fetches at `1.5 MB` (both `Content-Length` pre-check and streaming byte counter), crawl depth at `2`, and `1,000` open-web pages per run.
- **Strict Validation & Attribution**: Validation-only documents are isolated from training sampling (`WebCorpus`), every document tracks full attribution (`url`, `title`, `published_at`, `fetched_at`, `license`, `content_hash`), and `/api/archive/remove` purges matching URLs/domains from both SQLite and active training batches while blocking re-ingestion.

---

## Evaluation Suite & Experimental BPE Comparison

- **Fixed Never-Trained-On Benchmark ([`benchmark_eval.py`](./benchmark_eval.py))**:
  - Evaluates **16 unseen passages** (`4` each in *Science & AI*, *Encyclopedia*, *Code & Tech*, *Literature*; `11,100` chars total) locked out via exclusion hashes so neither `WebCorpus` nor `LiveLoRAEngine` can train on benchmark passages.
  - Computes per-domain Loss, BPC, **Bits-Per-Byte (`BPB`)**, Perplexity, and Accuracy, firing `regression_alert` whenever new updates degrade held-out benchmark loss beyond threshold.
- **Fair Char vs. Byte-Level BPE Comparison ([`bpe_experiment.py`](./bpe_experiment.py))**:
  - Compares the 98-token character-level `InternetNetV2` (`96d · 4h · 10L · ctx768`, ~`1.12M` params) against `ExperimentalBPENet` (`96d · 4h · 8L · ctx256`, `2,048`-token Byte-Level BPE tokenizer trained on non-benchmark archive text, ~`1.08M` params) using vocabulary-invariant **Bits-Per-Byte (`BPB = total_NLL_nats / (ln(2) * total_utf8_bytes)`)** on the exact same 16 locked benchmark passages.

---

## Standalone + Always-On Cloud Email Reporter

Progress notifications stay active across **all power states** — inside Antigravity, standalone on Windows after closing Antigravity, and in GitHub's cloud even after the laptop shuts down:

```mermaid
flowchart TD
    L["Windows Laptop Awake (WebNetEmailReporter every 10 min)"] --> TK["email_reporter.py --tick"]
    TK --> API["Query http://127.0.0.1:8000 Telemetry"]
    API --> SYNC["Update Private GitHub Gist (webnet_telemetry.json)"]
    TK -- ">= 28 min since last email" --> SMTP1["Send Live HTML Progress Report (Gmail SMTP :465)"]
    SMTP1 --> SYNC

    GA["GitHub Actions Cloud Cron (*/30 * * * * 24/7)"] --> CK["email_reporter.py --cloud-check"]
    CK --> RG["Read Private GitHub Gist"]
    RG -- "Email sent < 24 min ago" --> SK["Skip Duplicate Cleanly"]
    RG -- "Laptop Closed / Offline (>= 24m no email, >= 15m stale heartbeat)" --> SMTP2["Send 'Offline Alert - Laptop Closed' + Last Recorded Step & Metrics"]
    SMTP2 --> RG
```

---

## Model, Bridges & Applied Workbench Internals

### `InternetNetV2` (`brain_v2.py`)
- **Vocabulary & Tie**: `98`-token printable ASCII + control vocabulary weight-tied cleanly between `tok_emb` and `head` (`98 × 96`).
- **Pre-RMSNorm Blocks (`×10`)**: Causal Multi-Head Self-Attention (`4` heads, `head_dim = 24`) with **Rotary Position Embeddings (RoPE, `base = 100,000`)**, **KV-cached decoding** (`forward_cached`), and **SwiGLU Feed-Forward** (`256` hidden dim).
- **Optimization**: Decoupled AdamW (`wd = 0.04` on 2D weights, `0.0` on norms/embeddings), softmax Z-loss (`1e-4 · logsumexp(z)²`), `200`-step linear warmup + cosine decay, EMA shadow model (`decay = 0.996`), and atomic checkpointing (`checkpoints/webnet_v2.pt` & `webnet_v2_best.pt`).

### Applied Tools & External AI Bridges
- **Strict-Evidence RAG + Native PyTorch LoRA ([`lora_engine.py`](./lora_engine.py))**: Wraps `HuggingFaceTB/SmolLM2-135M-Instruct` in pure-PyTorch `LoRALinear` (`q/k/v/o_proj`, `r = 8`, `α = 16`, zero `peft` dependency). Answers archive questions strictly from FTS5 + TF-IDF sources with URLs and publication/retrieval dates, explicitly abstaining when the archive lacks sufficient evidence.
- **Google Gemini Neural Bridge ([`gemini_bridge.py`](./gemini_bridge.py))**: Connects Gemini (`gemini-2.5-flash` / `pro` / `flash-lite`) via function calling to `InternetNetV2` forward generation, anomaly scoring, 32-bit arithmetic compression, archive search, live crawling, benchmark runs, and BPE stats.
- **xAI Grok Autonomous Teacher ([`grok_trainer.py`](./grok_trainer.py))**: Connects Grok (`grok-3-mini` / `grok-3` / `grok-4-0709`) to inspect weak domains, tune `lr_scale` and speed modes safely, dispatch targeted crawls, and synthesize dense curriculum lessons.
- **Anomaly Scorer, 32-Bit Neural Codec & Ghost Editor ([`utility_suite.py`](./utility_suite.py))**: Sliding-window CE line anomaly detector, genuine 32-bit Witten–Neal–Cleary lossless arithmetic coder backed by `InternetNetV2` CDFs with bit-exact roundtrip verification, safe local folder indexer, and KV-cached inline autocomplete.

---

## Project File Map

| File / Path | Purpose |
|---|---|
| [`brain_v2.py`](./brain_v2.py) | `InternetNetV2` (`96d·4h·10L·ctx768`), RoPE + KV cache, Logit Lens, SVD PCA, decoupled AdamW, async EMA eval, `WebCorpus` |
| [`robots_crawler.py`](./robots_crawler.py) | `WebNetBot/2.0` RFC 9309 `robots.txt` + sitemap crawler, SSRF/XXE/gzip-bomb/redirect protections, `200` `PUBLIC_SEED_URLS` |
| [`curated.py`](./curated.py) | `CuratedCrawler` cycling 8 curated public APIs + open-web crawler with source health/cooldowns & domain boost weights |
| [`archive_db.py`](./archive_db.py) | SQLite WAL + FTS5 archive, hybrid TF-IDF search, attribution (`published_at`, `license`, `content_hash`), source removal & blocklist |
| [`benchmark_eval.py`](./benchmark_eval.py) | `FixedBenchmarkSuite` (`16` unseen passages across 4 domains), exclusion hashes, per-domain metrics & regression alert |
| [`bpe_experiment.py`](./bpe_experiment.py) | `ExperimentalBPENet` (`2048`-vocab Byte-Level BPE) and fair invariant BPB comparison vs. 98-char `InternetNetV2` |
| [`lora_engine.py`](./lora_engine.py) | Pure-PyTorch `LoRALinear` on `SmolLM2-135M-Instruct` and strict-citation/abstention RAG assistant |
| [`utility_suite.py`](./utility_suite.py) | Sliding-window CE anomaly scorer, lossless 32-bit arithmetic neural codec, safe local indexer, KV-cached autocomplete |
| [`gemini_bridge.py`](./gemini_bridge.py) | Google Gemini API function-calling bridge directly wired to WebNet v2 tools |
| [`grok_trainer.py`](./grok_trainer.py) | xAI Grok API autonomous curriculum teacher and domain-aware trainer |
| [`server_v2.py`](./server_v2.py) | Dual-stack (`127.0.0.1` + `::1:8000`) FastAPI server, `/ws` broadcast, and full REST API |
| [`run_forever.py`](./run_forever.py) | 24/7 crash-recovery watchdog supervisor with rotating logs & PID tracking |
| [`email_reporter.py`](./email_reporter.py) | Standalone Gmail SMTP reporter (`--once`, `--tick`, `--cloud-check`, `--dry-run`) synced via private GitHub Gist |
| [`start_fulltime.bat`](./start_fulltime.bat) / [`stop_fulltime.bat`](./stop_fulltime.bat) | Windows background service launch and clean shutdown scripts |
| [`setup_email_reporter.bat`](./setup_email_reporter.bat) / [`stop_email_reporter.bat`](./stop_email_reporter.bat) | Windows 10-min heartbeat + 30-min email Task Scheduler setup and teardown scripts |
| [`.github/workflows/cloud_progress_monitor.yml`](./.github/workflows/cloud_progress_monitor.yml) | Always-on 30-minute GitHub Actions cloud fallback & offline alert workflow |
| [`.github/workflows/pr_review.yml`](./.github/workflows/pr_review.yml) | Automated PR lint (`flake8`, syntax, secret guard, linked issue check) |
| [`tests/`](./tests) | Automated unit & security regression tests (`test_crawler_and_safety.py`, `test_email_reporter.py`) |
| [`static/`](./static) | Full-window dark engineering UI, HiDPI Canvas network/attention/Logit Lens/PCA visualizers & Applied Workbench |
| [`PROCESS.md`](./PROCESS.md) & [`docs/training_snapshot.json`](./docs/training_snapshot.json) | Chronological engineering build log and sanitized live checkpoint telemetry export |

---

## Quickstart & Configuration

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Optional `.env` Configuration (Never Committed)
Create `.env` in the repository root for external integrations and standalone/cloud reporting:
```env
GEMINI_API_KEY=your_google_ai_key
XAI_API_KEY=your_xai_grok_key
GMAIL_APP_PASSWORD=your_16_char_google_app_password
REPORT_TO_EMAIL=you@gmail.com
HEARTBEAT_GIST_ID=your_secret_gist_id
HEARTBEAT_GH_TOKEN=your_github_token_with_gist_scope
```

### 3. Run Locally
```bash
python server_v2.py
```
Open **`http://localhost:8000`** (dual-stack `127.0.0.1:8000` and `[::1]:8000`).

### 4. Run 24/7 in Background + Standalone Emails (Windows)
```bat
start_fulltime.bat
setup_email_reporter.bat
```
Stop cleanly anytime:
```bat
stop_fulltime.bat
stop_email_reporter.bat
```
Test the email template safely without sending:
```bash
python email_reporter.py --dry-run
```

---

## Testing & Verification

Run the automated test suite covering SSRF/redirect/XXE/gzip-bomb defenses, RFC 9309 `robots.txt`, rate-limit backoff, validation isolation, fixed benchmark exclusions, archive attribution/removal, BPE BPB math, AI bridges, and standalone + cloud SMTP reporting:

```bash
python -m pytest -v
```
Latest verified run: **`19 passed`**.

Run static checks:
```bash
python -m flake8 --max-line-length=120 --extend-ignore=E203,W503 --count email_reporter.py tests/
```

---

## REST & WebSocket API Reference

| Method & Route | Purpose |
|---|---|
| `WS /ws` | Live monotonic `seq` telemetry broadcast (`nodes`, `edges`, `attention`, `logit_lens`, `embedding_pca`, `val_metrics`, `lora`, `crawler`, `fixed_benchmark`) |
| `GET /api/state` | Full current system & telemetry snapshot |
| `POST /api/control` | Training controls (`toggle_run`, `step`, `speed`, `lr`, `lr_scale`, `toggle_source`, `auto_crawl`, `fetch_now`, `reset_crawl_run`, `save_checkpoint`, `reset`) |
| `POST /api/checkpoint/save` | Trigger immediate atomic checkpoint save (`checkpoints/webnet_v2.pt`) |
| `POST /api/crawl` & `GET /api/crawler/robots` | Enqueue public URL/topic into `WebNetBot/2.0` & inspect `robots.txt` cache, sitemaps, frontier, and rate-limit state |
| `POST /api/predict` | Prompt Lab EMA generation (`max_new_tokens`, `temperature`, `top_p`, `top_k`, `rep_penalty`, `greedy`) |
| `GET /api/benchmark` & `POST /api/benchmark/run` | View fixed 16-passage benchmark history, domain breakdown & regression alerts, or trigger evaluation |
| `GET /api/experiment/bpe/state` & `POST /api/experiment/bpe/run` / `auto` | Inspect, step, or auto-train `ExperimentalBPENet` (`2048` BPE) vs. `InternetNetV2` on BPB |
| `GET /api/archive/stats` / `search` / `digest` | Query SQLite WAL + FTS5 archive, BM25 + TF-IDF hits with attribution, and keyword radar |
| `POST /api/archive/remove`, `GET /api/archive/blocked`, `POST /api/archive/unblock` | Purge source URLs/domains from SQLite & active corpus and manage `blocked_sources` |
| `POST /api/score` & `POST /api/compress` | Cross-entropy anomaly scoring & lossless 32-bit arithmetic neural codec |
| `POST /api/local/ingest` & `POST /api/complete` | Index safe local directories & run KV-cached inline ghost autocomplete |
| `GET /api/lora/state` & `POST /api/lora/load` / `train` / `auto` | Load `SmolLM2-135M-Instruct` and run pure-PyTorch LoRA updates |
| `POST /api/rag/ask` | Strict-evidence cited RAG Q&A (abstains cleanly when evidence is insufficient) |
| `GET /api/gemini/state` & `POST /api/gemini/config` / `ask` | Configure and prompt the Google Gemini function-calling bridge |
| `GET /api/grok/state` & `POST /api/grok/config` / `auto` / `train` / `ask` | Configure, run autonomous curriculum steps, or prompt xAI Grok |

---

## Process Log, Contributing & License

- **Build History**: Read [`PROCESS.md`](./PROCESS.md) for the full chronological engineering log alongside [`docs/training_snapshot.json`](./docs/training_snapshot.json).
- **Contributing**: See [`CONTRIBUTING.md`](./CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](./CODE_OF_CONDUCT.md).
- **License**: Released under the [MIT License](./LICENSE).
