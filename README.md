# WebNet v2 — Live Self-Training Neural Network & Applied AI Observatory

> **100% real PyTorch training on curated live internet streams + pure-PyTorch LoRA + persistent SQLite FTS5 RAG + full-window mechanistic interpretability studio — running 24/7 on CPU with zero simulated telemetry.**

[![Python 3.14+](https://img.shields.io/badge/Python-3.14+-3776ab?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-2.13%2Bcpu-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket%20%2B%20REST-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/Telemetry-100%25%20Real%20Tensors-4cc38a?style=flat-square)](#100-real-non-simulated-design)

**WebNet v2** continuously ingests quality-scored, deduplicated articles from **8 curated public knowledge feeds** (plus optional local notes/codebases), trains a **10-block / 21-hidden-layer causal Transformer (`96d · 4h · 10L · ctx768`, 1,117,344 parameters)** in real time on CPU, visualizes internal activations, gradients, attention heads, **Logit Lens** depth predictions, and **2D SVD embedding geometry** over dual-stack `http://localhost:8000`, and powers **4 real applied tools** alongside a persistent SQLite FTS5 knowledge archive and native PyTorch LoRA-adapted **`SmolLM2-135M-Instruct`** assistant.

---

## Key Observed Results (`docs/training_snapshot.json` @ Step `23,455`)

| Metric | Untrained Baseline | Live Trained (`step 23,455`) | Shuffled-Char Control (`step 23,220`) |
|---|---|---|---|
| **Tokens Seen** | `0` | **`18,303,744`** | Control probe |
| **Train Cross-Entropy Loss** | `4.584` (`ln 98`) | **`1.381` (EMA)** / `1.138` (prose probe) | `5.415` |
| **Held-Out Val Loss (Unseen Tails)** | `4.584` | **`1.424`** (`best: 1.115` across 114 val docs) | — |
| **Bits per Character (BPC)** | `6.613 bpc` | **`1.992 bpc`** (`1.642 bpc` on clean prose) | `7.812 bpc` |
| **Perplexity** | `97.9` | **`3.98`** (`3.12` on clean prose) | `224.77` |
| **Next-Character Accuracy** | `2.2%` | **`60.7%` (EMA)** / `58.7%` (val) | `8.4%` |
| **Lossless Neural Compression** | — | **`86 B → 21 B`** (`zlib -9`: `78 B`, **100% exact decode**) | — |

> Why the shuffled-character control matters: scrambling the characters preserves exact letter frequencies while destroying syntax. Perplexity shoots **72× worse** (`3.12 → 224.77`), proving the model learned real English & technical token dependencies rather than character counts.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sources["Curated Public Sources & Local Notes"]
        direction TB
        S1["arXiv CS/ML/Physics Atom API"]
        S2["OpenAlex Peer-Reviewed Abstracts"]
        S3["Europe PMC Biomedical/AI"]
        S4["Wikipedia + Wikisource"]
        S5["StackOverflow Q&A API"]
        S6["GitHub ML/AI READMEs"]
        S7["Project Gutenberg + News RSS"]
        S8["Local Notes & Code Indexer"]
    end

    subgraph Hygiene["Data Engineering Pipeline (brain_v2.py & curated.py)"]
        direction TB
        F1["SSRF Safety Check (_is_safe)"]
        F2["NFKC Clean + ASCII Normalization"]
        F3["Quality Decomposition (alpha, en, richness)"]
        F4["SHA-256 + 5-Word Jaccard Dedup (>=0.72)"]
        F5["Non-Overlapping Train / Val Split"]
        F1 --> F2 --> F3 --> F4 --> F5
    end

    subgraph Storage["Dual Memory Layer"]
        M1["Rolling Tensor Corpus (max 120 docs, document packing to 768)"]
        M2["Permanent SQLite FTS5 Archive (data/webnet_archive.db)"]
    end

    subgraph Models["PyTorch Training & Inference Engines"]
        direction TB
        N1["InternetNetV2 (96d, 4h, 10L, ctx768, 1.12M params)"]
        N2["EMA Shadow Model (decay=0.996) + _eval_model"]
        N3["LiveLoRAEngine (SmolLM2-135M-Instruct + 921.6K LoRA A/B)"]
        N1 -- "EMA sync" --> N2
    end

    subgraph API["FastAPI + WebSocket Server (Dual-Stack ::1 & 127.0.0.1:8000)"]
        WS["/ws Live Seq Telemetry Broadcast"]
        REST["REST Controls, Archive, Scorer, Codec, Autocomplete & RAG"]
    end

    subgraph UI["Full-Window Workbench UI (static/)"]
        U1["Observatory: 23-Col Graph, Attention, Logit Lens, Weights, SVD PCA"]
        U2["Applied Tools: RAG Assistant, FTS5 Digest, Anomaly+Codec, Ghost Editor"]
    end

    Sources --> Hygiene
    F5 --> M1
    F5 --> M2
    M1 -- "Quality / Anti-Oversample Batches" --> N1
    M1 -- "Unseen Val Tails" --> N2
    M2 -- "BM25 + TF-IDF Hybrid Retrieval" --> N3
    M2 -- "Online LoRA Steps" --> N3
    N1 --> WS
    N2 --> REST
    N3 --> REST
    WS --> UI
    REST --> UI
```

---

## Real-Time 4-Phase Training & Interpretability Loop

Every step in `LiveTrainerV2` executes real PyTorch autograd passes and emits lock-free telemetry frames keyed by monotonic `seq` counters:

```mermaid
sequenceDiagram
    participant C as WebCorpus (CPU)
    participant T as InternetNetV2 (Train Thread)
    participant O as Decoupled AdamW + EMA
    participant E as Async Eval Thread (_eval_model)
    participant B as Browser UI (/ws)

    C->>T: sample_batch(bs=2, ctx=768) + pack short docs
    T->>T: Phase 1 Forward (retain_grad on 21 layer taps)
    T-->>B: Emit phase="forward" + OV/SwiGLU edges
    T->>T: Phase 2 Cross-Entropy + Z-Loss (1e-4 * logsumexp^2)
    T-->>B: Emit phase="loss" + Logit Lens (Emb..B10..Final)
    T->>T: Phase 3 loss.backward() real autograd gradients
    T-->>B: Emit phase="backward" + layer ||∇W||
    T->>O: Phase 4 clip_grad_norm_(1.25) -> AdamW -> EMA update
    O-->>B: Emit phase="update" + ΔW/W + √v + 2D SVD PCA (every 20 steps)
    E->>O: Every 25 steps: clone EMA shadow weights non-blockingly
    E->>C: compute_val_metrics() across 4 held-out domains
    E-->>E: Save webnet_v2_best.pt on new best val_loss
```

---

## Model & Optimization Internals (`brain_v2.py`)

### `InternetNetV2` Architecture (`96d · 4h · 10L · ctx768` — 21 Hidden Neural Layers)
- **Token Embeddings**: `98`-token printable ASCII + control vocabulary weight-tied cleanly between `tok_emb` and LM `head` (`98 × 96`).
- **Pre-RMSNorm Blocks (`×10`)**:
  - **Causal Multi-Head Self-Attention** (`4` heads, `head_dim = 24`) with **Rotary Position Embeddings (RoPE, `base = 100,000`)** enabling seamless `ctx96 → ctx768` context expansion without discarding existing learned weights, plus exact **KV-cached incremental decoding** (`forward_cached`).
  - **SwiGLU Feed-Forward** (`SiLU(W_gate · x) ⊙ W_val · x → W_proj`, hidden width `256`).
- **Regularization & Optimizer**:
  - **Decoupled Weight Decay**: `weight_decay = 0.04` on 2D projection matrices; `0.0` on 1D `RMSNorm` scales and tied embeddings. Backward-compatible optimizer migration (`_load_optimizer_compat`) preserves AdamW `exp_avg` / `exp_avg_sq` momentum across checkpoint upgrades.
  - **Softmax Z-Loss**: `1e-4 · (logsumexp(logits))²` stabilizes logit magnitude (`max|z|`) in deep 10-block training while keeping reported `ce_loss` & `BPC` exact.
  - **Adaptive Warmup + Cosine Decay + Persistent LR Scale**: `200`-step linear warmup to `2.5e-3`, cosine decay to `2e-4` over `15,000` steps, scaled interactively (`0.25×`–`2×`) without being overwritten on the next training step.

---

## 5 Interactive Observatory Views + 4 Applied Real Tools

```mermaid
flowchart TD
    UI["http://localhost:8000 Dual-Mode Workbench"] --> V1["Tab 1: Neural Observatory"]
    UI --> V2["Tab 2: Applied Tools (2x2 Grid)"]

    V1 --> O1["Network: 23-Col Transformer Mesh, OV & SwiGLU Circuits, Residual Arcs"]
    V1 --> O2["Attention: 40 Heads (B1..B10), Bit Entropy & Lookback Span Roles"]
    V1 --> O3["Logit Lens: Emb -> Block 1..10 Target Rank & Entropy Collapse"]
    V1 --> O4["Weights: ||W||, ||∇W||, AdamW √v RMS, Zero% Sparsity & ΔW/W"]
    V1 --> O5["Embeddings: Real 2D SVD Projection (98x96) + Active Context Trajectory"]

    V2 --> T1["Tool 1: SmolLM2-135M + Native PyTorch LoRA (921.6K) + Cited RAG Q&A"]
    V2 --> T2["Tool 2: Permanent SQLite FTS5 Knowledge Archive & TF-IDF Topic Digest"]
    V2 --> T3["Tool 3: Perplexity Anomaly Detector & 32-bit Lossless Arithmetic Codec"]
    V2 --> T4["Tool 4: Safe Local Folder Indexer & Inline Tab Ghost Autocomplete"]
```

### Applied Tools Breakdown
1. **Curated RAG + Live LoRA Assistant (`lora_engine.py`)**: Wraps `HuggingFaceTB/SmolLM2-135M-Instruct` (`256.6 MB` cached locally with offline `local_files_only` loading) in pure-PyTorch `LoRALinear` (`q/k/v/o_proj`, `r=8`, `α=16`, zero `peft` dependency). Trains over archived web/local documents (`max_length=512`) and answers grounded questions with inline `[1] [2]` citations across a `2,048`-token context.
2. **Permanent SQLite FTS5 Archive & Digest Radar (`archive_db.py`)**: Replaces rolling memory eviction with WAL-mode SQLite + `FTS5` `bm25()` + scikit-learn `TfidfVectorizer` cosine reranking across all deduplicated documents.
3. **Anomaly Scorer & Exact Lossless Neural Codec (`utility_suite.py`)**:
   - **`/api/score`**: Computes sliding-window cross-entropy loss per character & per line against held-out baseline BPC, pinpointing garbled, non-English, or corrupted lines (`⚠`).
   - **`/api/compress`**: Genuine 32-bit **Witten–Neal–Cleary arithmetic range coder** driven step-by-step by quantized `InternetNetV2` EMA softmax CDFs, comparing compressed size vs. raw UTF-8 and `zlib -9` with automatic **bit-for-bit lossless decode verification**.
4. **Local Code/Notes Indexer & Ghost Autocomplete (`utility_suite.py`)**: Safely indexes `.py`, `.md`, `.txt`, `.json`, `.ts`, `.js`, etc. (filtering out `.git`, binaries, checkpoints, and credential files) into both SQLite and live training batches, powering a `Tab`-accept ghost-text editor via KV-cached `WebNet` or `SmolLM2-LoRA`.

---

## Project File Map

| File | Role |
|---|---|
| [`brain_v2.py`](./brain_v2.py) | `InternetNetV2` (`96d·4h·10L·ctx768`), RoPE + KV cache, `Logit Lens`, SVD PCA, decoupled AdamW, async EMA eval, `WebCorpus` quality & Jaccard dedup |
| [`curated.py`](./curated.py) | 8 curated async fetchers, `_is_safe()` SSRF guard, per-source health/cooldowns, interactive toggles, dual Wiki + arXiv topic search |
| [`archive_db.py`](./archive_db.py) | Thread-safe SQLite WAL + FTS5 full-text archive, hybrid TF-IDF search, and topic keyword digest builder |
| [`utility_suite.py`](./utility_suite.py) | Sliding-window CE anomaly scorer, 32-bit neural arithmetic compressor/decompressor, safe local folder indexer, KV-cached autocomplete |
| [`lora_engine.py`](./lora_engine.py) | Pure-PyTorch `LoRALinear` (`SmolLM2-135M-Instruct`), adapter checkpointing, online LoRA loop, grounded RAG (`2048` ctx) |
| [`server_v2.py`](./server_v2.py) | Dual-stack `localhost` (`127.0.0.1` + `::1`) FastAPI server, `/ws` telemetry broadcaster, all REST tool & control routes |
| [`run_forever.py`](./run_forever.py) | 24/7 crash-recovery watchdog supervisor with rotating logs & clean PID tracking |
| [`start_fulltime.bat`](./start_fulltime.bat) / [`stop_fulltime.bat`](./stop_fulltime.bat) | Windows background Task Scheduler / headless launch & clean listener shutdown helpers |
| [`static/index.html`](./static/index.html), [`style_v2.css`](./static/style_v2.css), [`app_v2.js`](./static/app_v2.js) | Full-window dark engineering UI, HTML5 HiDPI canvas network & interpretability renderers, Applied Tools 2×2 workbench |
| [`brain.py`](./brain.py), [`server.py`](./server.py), [`static/app.js`](./static/app.js), [`static/style.css`](./static/style.css) | Original v1 3-layer baseline preserved for reference |
| [`PROCESS.md`](./PROCESS.md) & [`docs/training_snapshot.json`](./docs/training_snapshot.json) | Complete chronological engineering build log + sanitized live metrics export |

---

## Quickstart

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Interactively (All Platforms)
```bash
python server_v2.py
```
Open **`http://localhost:8000`** (dual-stack `127.0.0.1:8000` and `[::1]:8000`).  
*(Note: Wait ~15–20 seconds after launch for PyTorch initialization before the first page load; initial corpus seeds automatically from live curated sources, and the optional `SmolLM2-135M-Instruct` LoRA weights download only when clicked in `Applied Tools`.)*

### 3. Run Full-Time in Background (Windows)
```bat
start_fulltime.bat
```
Stop cleanly anytime with:
```bat
stop_fulltime.bat
```

---

## REST & WebSocket API Reference

| Method & Route | Purpose |
|---|---|
| `WS /ws` | Live monotonic `seq` telemetry stream (`nodes`, `edges`, `attention`, `logit_lens`, `embedding_pca`, `val_metrics`, `lora`, `crawler`) |
| `GET /api/state` | Current full v4 telemetry snapshot |
| `POST /api/control` | Training control (`toggle_run`, `step`, `speed`, `lr`, `lr_scale`, `toggle_source`, `auto_crawl`, `fetch_now`, `reset`) |
| `POST /api/crawl` | Queue custom public URL or topic (auto-searches both Wikipedia & arXiv) |
| `POST /api/predict` | Prompt Lab EMA generation with per-token probability, entropy, `top_k`, `top_p`, `rep_penalty`, `greedy` |
| `POST /api/checkpoint/save` | Trigger immediate atomic save (`checkpoints/webnet_v2.pt`) |
| `GET /api/archive/stats` / `search` / `digest` | Query permanent SQLite FTS5 archive & topic keywords |
| `POST /api/score` & `POST /api/compress` | Cross-entropy anomaly scoring & lossless 32-bit neural arithmetic compression |
| `POST /api/local/ingest` & `POST /api/complete` | Index safe local text/code directories & generate inline ghost completions |
| `POST /api/lora/load` / `train` / `auto` & `POST /api/rag/ask` | Load `SmolLM2-135M-Instruct`, run PyTorch LoRA steps, and run cited archive RAG Q&A |

---

## Full Build Process & Timeline

Every stage of how this project evolved from a basic online char-LM prototype into a real 24/7 research observatory and applied AI toolset is documented in **[PROCESS.md](./PROCESS.md)** alongside the real metrics snapshot in **[docs/training_snapshot.json](./docs/training_snapshot.json)**.
