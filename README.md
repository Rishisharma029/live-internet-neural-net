# WebNet v2 — Live Self-Training Neural Network & Applied AI Observatory

> **100% real PyTorch continual learning on live open-internet streams (`WebNetBot/2.0` + 8 curated APIs) + fixed unseen benchmark & regression guardrails + experimental BPE BPB lab + pure-PyTorch LoRA + strict-attribution SQLite FTS5 RAG + Gemini/Grok bridges + always-on cloud shutdown email monitor — zero simulated telemetry.**

[![Python 3.14+](https://img.shields.io/badge/Python-3.14+-3776ab?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-2.13%2Bcpu-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket%20%2B%20REST-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Pytest](https://img.shields.io/badge/Tests-28%20Passing-4cc38a?style=flat-square)](#testing--verification)
[![Security](https://img.shields.io/badge/Security-Policy%20Included-1f6feb?style=flat-square)](./SECURITY.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](./LICENSE)

**WebNet v2** continuously ingests quality-scored prose **and AST-verified source code** from **8 curated knowledge APIs** (including real `.py`/`.ts`/`.js`/`.rs`/`.go`/`.sql` files via GitHub Trees API) and an **RFC 9309 `robots.txt`-compliant open-web crawler** seeded across **200 public URLs**. It trains a **10-block / 21-hidden-layer causal Transformer (`96d · 4h · 10L · ctx768`, 1,117,344 params)** with **surprise-weighted replay** and **domain-balanced eviction**, runs a **4,096-token Fill-in-the-Middle (FIM) BPE engine** (`ExperimentalBPENet`) plus **auto-cached `SmolLM2-135M-Instruct` pure-PyTorch LoRA & AST-verified Coding Assistant**, evaluates both **16 unseen fixed passages** and **12 isolated subprocess Python `pass@1` coding tasks**, and reports live across **Windows (`5m` tick + shutdown hook) + GitHub Actions + Google Apps Script**.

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
flowchart TB
    subgraph Sources["1. Live Knowledge Sources"]
        C1["8 Curated APIs<br/>arXiv, OpenAlex, Europe PMC, Wikipedia,<br/>StackExchange, GitHub Code + READMEs, Gutenberg, News"]
        C2["WebNetBot/2.0 Open Crawler<br/>200 Seed URLs, Sitemaps, HN Live"]
        C3["AST-Indexed Local Codebase<br/>utility_suite.py (symbols + snippets)"]
    end

    subgraph Guard["2. Code-Aware Security & Hygiene Pipeline"]
        G1["SSRF DNS/IP & Redirect Guard<br/>is_safe_public_url()"]
        G2["RFC 9309 robots.txt & Backoff<br/>12s+ delay, 1.5 MB stream cap"]
        G3["Code AST + Prose Quality Filter<br/>SHA-256 + 5-word Jaccard + Blocklist"]
        G4["Domain-Balanced + Surprise Replay<br/>Benchmark Exclusion & Val Split"]
        G1 --> G2 --> G3 --> G4
    end

    subgraph Memory["3. Dual Storage & Archive Replay"]
        M1["Rolling Tensor Corpus<br/>WebCorpus ctx768, domain-balanced eviction"]
        M2["SQLite WAL + FTS5 Archive<br/>data/webnet_archive.db"]
    end

    subgraph Engines["4. PyTorch Models, Real Verifiers & AI Bridges"]
        E1["InternetNetV2 (96d, 4h, 10L, ctx768)<br/>1,117,344 params + EMA Shadow"]
        E2["FixedBenchmark (16 docs) & CodingBenchmark (12 Pass@1 tasks)<br/>+ 4,096-token FIM ExperimentalBPENet"]
        E3["LiveLoRAEngine (SmolLM2-135M Auto-Cached)<br/>Pure-PyTorch LoRA, Cited RAG & Verified Code Assist"]
        E4["Isolated Python -I Verifier (code_eval.py)<br/>+ Gemini & Grok Live Bridges"]
        E1 --> E2
        E3 --> E4
    end

    subgraph Server["5. FastAPI Server (localhost:8000)"]
        WS["WebSocket /ws<br/>Real-Time Seq Telemetry"]
        API["REST API<br/>Control, RAG, Bench, BPE, Archive"]
    end

    subgraph Ops["6. 24/7 Watchdog & Cloud Email Monitor"]
        O1["run_forever.py Watchdog<br/>WebNetLiveTrainer"]
        O2["email_reporter.py<br/>5m Heartbeat Tick + 28m+ SMTP + Shutdown Hook"]
        O3["Cloud Failover (15m-30m)<br/>GitHub Actions + Google Apps Script"]
        O2 --> O3
    end

    C1 --> G1
    C2 --> G1
    C3 --> G1
    G4 --> M1
    G4 --> M2
    M1 --> E1
    M2 --> E3
    E1 --> WS
    E2 --> API
    E3 --> API
    E4 --> API
    O1 --> API
    API --> O2
```

---

## Real-Time 4-Phase Training & Evaluation Loop

Every training step in `LiveTrainerV2` runs real PyTorch autograd backward passes and streams telemetry frames keyed by monotonic `seq` counters:

```mermaid
sequenceDiagram
    participant C as "WebCorpus CPU"
    participant T as "InternetNetV2 Train Thread"
    participant O as "Decoupled AdamW + EMA"
    participant E as "Async Eval & Benchmark"
    participant B as "Browser Workbench /ws"

    C->>T: sample_batch(bs=2, ctx=768) from train-only docs
    T->>T: Phase 1 Forward (21 hidden layer taps, RoPE)
    T-->>B: Emit phase=forward + OV & SwiGLU edge flow
    T->>T: Phase 2 Cross-Entropy + Z-Loss
    T-->>B: Emit phase=loss + Logit Lens (Emb through B1..B10 to Final)
    T->>T: Phase 3 loss.backward() real autograd gradients
    T-->>B: Emit phase=backward + per-layer grad norms
    T->>O: Phase 4 clip_grad_norm_(1.25), AdamW, EMA (0.996)
    O-->>B: Emit phase=update + dW/W + sqrt(v) + 2D SVD PCA
    E->>O: Every 25 steps: snapshot EMA shadow weights
    E->>C: Eval 4-domain val tails + 16 locked benchmark docs
    E-->>E: Update regression_alert & save webnet_v2_best.pt
```

---

## Security, Crawling & Attribution Pipeline

All open-web acquisition passes through [`robots_crawler.py`](./robots_crawler.py) and [`archive_db.py`](./archive_db.py):

```mermaid
flowchart TD
    Q["200 Seed URLs + 44 Origins<br/>Sitemaps + HN Live + User URLs"] --> S{"is_safe_public_url()<br/>DNS & CIDR Check"}
    S -- "Private, Loopback, or Metadata IP" --> R1["Block Safely<br/>SSRF Rejected"]
    S -- "Public IP + Safe Scheme" --> RB["Fetch & Cache robots.txt<br/>256 KB max, 1h TTL, RFC 9309"]
    RB -- "Disallow or Crawl-delay over 90s" --> R2["Respect Disallow<br/>Skip Domain"]
    RB -- "Allowed" --> RL["Enforce 12s+ Domain Delay<br/>WebNetBot/2.0 User-Agent"]
    RL --> HT["Stream HTML/XML (1.5 MB Cap)<br/>Redirect Hop Re-Validation"]
    HT -- "HTTP 429 or Repeated 403" --> BK["Exponential Backoff<br/>15m Domain Pause"]
    HT -- "200 OK Clean Extract" --> AT["Store Full Attribution<br/>url, title, domain, date, license, hash"]
    AT --> DB["SQLite FTS5 Archive<br/>data/webnet_archive.db"]
    RM["POST /api/archive/remove"] --> BL["Purge Archive + WebCorpus<br/>Save blocked_sources Tombstone"]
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
  - Compares the 98-token character-level `InternetNetV2` (`96d · 4h · 10L · ctx768`, ~`1.12M` params) against `ExperimentalBPENet` (`96d · 4h · 8L · ctx256`, **`4,096`-token Byte-Level BPE + Fill-in-the-Middle (`<fim_prefix>`, `<fim_suffix>`, `<fim_middle>`)** trained on curated prose + source code) using vocabulary-invariant **Bits-Per-Byte (`BPB`)** on the exact same 16 locked benchmark passages.
- **Real Subprocess Coding `Pass@1` Benchmark & AST Verifier ([`code_eval.py`](./code_eval.py))**:
  - Evaluates **12 real algorithmic Python tasks** (e.g., `two_sum`, `binary_search`, `merge_intervals`, `valid_parentheses`, `flatten_list`, `longest_common_prefix`) by executing model completions against real hidden `assert` tests inside an **isolated `python -I` subprocess** (`2.5s` timeout, stripped env) alongside real `ast.parse()` diagnostics — **zero simulated accuracy metrics**.

---

## Standalone + Always-On Cloud Email Reporter

Progress notifications stay active across **all power states** — inside Antigravity, standalone on Windows after closing Antigravity, and via dual cloud failover (`Google Apps Script` + `GitHub Actions`) even after the laptop shuts down:

```mermaid
flowchart TD
    subgraph Laptop["Laptop Awake (Windows Task Scheduler)"]
        L1["WebNetEmailReporter Every 5m + Logon<br/>email_reporter.py tick"]
        L2["Query Local Telemetry<br/>http://127.0.0.1:8000"]
        L3["Send HTML + 3 PNG Charts<br/>Gmail SMTP 465 (every 28m+)"]
        L4["Shutdown Hook (stop_fulltime.bat)<br/>Mark Offline & Send Final Notice"]
        L1 --> L2 --> L3
    end

    subgraph Gist["Shared Cloud State"]
        SG["Private GitHub Gist<br/>webnet_telemetry.json"]
    end

    subgraph Cloud["Laptop Shut Down (Dual Cloud Redundancy)"]
        C1["Google Apps Script Trigger (Every 15m)<br/>docs/google_apps_script_monitor.js"]
        C2["GitHub Actions Workflow<br/>cloud_progress_monitor.yml (:12, :42 + dispatch)"]
        C3["Read Gist Heartbeat & Email Age"]
        C4["Skip Duplicate<br/>Email sent within 24m"]
        C5["Send Offline Alert + Metrics<br/>Gmail SMTP or Apps Script HTML"]
        C1 --> C3
        C2 --> C3
        C3 -- "Within 24m" --> C4
        C3 -- "Offline 15m+ & 24m+ since email" --> C5
    end

    L2 --> SG
    L3 --> SG
    L4 --> SG
    C1 -. "Optional workflow_dispatch" .-> C2
    C3 --> SG
    C5 --> SG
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
| [`code_eval.py`](./code_eval.py) | Isolated `python -I` subprocess verifier (`ast.parse` + unit tests) and locked 12-task `Pass@1` Coding Benchmark |
| [`bpe_experiment.py`](./bpe_experiment.py) | `ExperimentalBPENet` (`4,096`-vocab Byte-Level BPE + FIM special tokens) and fair invariant BPB comparison vs. 98-char `InternetNetV2` |
| [`lora_engine.py`](./lora_engine.py) | Pure-PyTorch `LoRALinear` on auto-cached `SmolLM2-135M-Instruct`, FIM + code-weighted LoRA, cited RAG & verified Code Assistant |
| [`utility_suite.py`](./utility_suite.py) | Sliding-window CE anomaly scorer, lossless 32-bit arithmetic codec, AST symbol local indexer, `analyze_code`, KV-cached autocomplete |
| [`gemini_bridge.py`](./gemini_bridge.py) | Google Gemini API function-calling bridge directly wired to WebNet v2 tools |
| [`grok_trainer.py`](./grok_trainer.py) | xAI Grok API autonomous curriculum teacher and domain-aware trainer |
| [`server_v2.py`](./server_v2.py) | Dual-stack (`127.0.0.1` + `::1:8000`) FastAPI server, `/ws` broadcast, and full REST API |
| [`run_forever.py`](./run_forever.py) | 24/7 crash-recovery watchdog supervisor with rotating logs & PID tracking |
| [`email_reporter.py`](./email_reporter.py) | Standalone Gmail SMTP reporter (`--once`, `--tick`, `--shutdown`, `--cloud-check`, `--dry-run`) synced via private GitHub Gist |
| [`start_fulltime.bat`](./start_fulltime.bat) / [`stop_fulltime.bat`](./stop_fulltime.bat) | Windows background service launch and shutdown-aware teardown (`--shutdown` Gist offline sync + final notice) |
| [`setup_email_reporter.bat`](./setup_email_reporter.bat) / [`stop_email_reporter.bat`](./stop_email_reporter.bat) | Windows 5-min + logon heartbeat & 30-min email Task Scheduler setup and teardown scripts |
| [`.github/workflows/cloud_progress_monitor.yml`](./.github/workflows/cloud_progress_monitor.yml) | Always-on GitHub Actions cloud fallback (`:12, :42` cron + `workflow_dispatch`) offline alert workflow |
| [`docs/google_apps_script_monitor.js`](./docs/google_apps_script_monitor.js) | Guaranteed 15-min Google Apps Script cloud monitor (can dispatch GitHub Actions + sends rich HTML fallback) |
| [`.github/workflows/pr_review.yml`](./.github/workflows/pr_review.yml) | Automated PR lint (`flake8`, syntax, secret guard, linked issue check) |
| [`tests/`](./tests) | Automated unit & security regression tests (`test_crawler_and_safety.py`, `test_email_reporter.py`) |
| [`static/`](./static) | Full-window dark engineering UI, HiDPI Canvas network/attention/Logit Lens/PCA visualizers & Applied Workbench |
| [`PROCESS.md`](./PROCESS.md), [`SECURITY.md`](./SECURITY.md) & [`docs/training_snapshot.json`](./docs/training_snapshot.json) | Engineering build log, security & sandbox policy, and sanitized live checkpoint telemetry export |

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
Latest verified run: **`28 passed`**.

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
| `GET /api/code/benchmark` & `POST /api/code/benchmark/run` | View or execute the 12-task isolated-subprocess Python `Pass@1` Coding Benchmark |
| `POST /api/code/assist` & `POST /api/code/analyze` | Archive-grounded Coding Assistant (generate/fix/review/explain + execution-verified LoRA) and AST + anomaly analyzer |
| `GET /api/experiment/bpe/state` & `POST /api/experiment/bpe/run` / `auto` | Inspect, step, or auto-train `ExperimentalBPENet` (`4,096` FIM BPE) vs. `InternetNetV2` on BPB |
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
