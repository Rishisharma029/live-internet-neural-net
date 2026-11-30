# Build Process & Engineering Evolution (`v1 → v4 + ctx768`)

This document captures the full step-by-step chronological build process of **WebNet**, documenting every architectural milestone, bug discovered via real runtime diagnostics, and quantitative verification result from initial prototype up to step `23,455`.

---

## Chronological Evolution Flowchart

```mermaid
flowchart TD
    P1["Stage 1: v1 Baseline Prototype\n(brain.py, server.py — basic char Transformer + open crawl)"]
    P2["Stage 2: Curated v2 Architecture\n(curated.py — 8 trusted sources, RoPE, SwiGLU, RMSNorm, EMA)"]
    P3["Stage 3: 100% Real Telemetry Audit\n(Removed Math.random pulses, exact OV & SwiGLU Jacobians, KV cache)"]
    P4["Stage 4: Scale Up & 24/7 Daemon\n(3L -> 10L / 21 hidden layers, full-window hero UI, Windows supervisor)"]
    P5["Stage 5: Dual-Stack Fix + Research Observatory\n(::1 + 127.0.0.1 bind, Logit Lens, SVD PCA, Z-loss, decoupled AdamW)"]
    P6["Stage 6: 4 Real Applied Utilities\n(SQLite FTS5 Archive, Anomaly Scorer + 32-bit Codec, SmolLM2 LoRA+RAG, Ghost Editor)"]
    P7["Stage 7: Context Expansion & Verification\n(ctx96 -> ctx768 lossless migration @ step 22.9k, proof-of-learning probe)"]

    P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7
```

---

## Stage-by-Stage Engineering Log

### Stage 1 — Initial Prototype (`brain.py`, `server.py`, `static/app.js`)
- Built the first live PyTorch character Transformer training on live web pages via FastAPI + WebSocket UI.
- **Limitation identified**: General web crawling risked pulling boilerplate/non-English noise, `v1` used a 3-layer GELU architecture with smaller capacity, and training state did not persist across sessions.

### Stage 2 — Curated Multi-Source Data Pipeline & `v2` Transformer (`curated.py`, `brain_v2.py`)
- Replaced open web noise with **8 curated public feeds**:
  1. `arXiv` Atom API (CS/AI/ML/Physics)
  2. `OpenAlex` Open-Access Abstracts
  3. `Europe PMC` Biomedical/AI Core Abstracts
  4. `Wikipedia` + `Wikisource` (`MediaWiki` random + search + link discovery)
  5. `StackOverflow` Top-Voted Technical Q&A (`stackexchange`)
  6. `GitHub` ML/AI Repository READMEs (`raw.githubusercontent.com`)
  7. `Project Gutenberg` Classic Prose (`gutendex.com` + `Wikisource` fallback)
  8. `BBC` / `NPR` Technology & Science RSS (`news`)
- Added `_is_safe()` SSRF guard blocking private/loopback IPs and `.local` hosts.
- Upgraded model components to **Llama-style Pre-RMSNorm**, **SwiGLU**, **RoPE**, weight-tied embeddings, cosine LR warmup/decay, gradient norm clipping, and **EMA shadow weights** (`decay=0.996`).

### Stage 3 — Zero-Simulation Telemetry Audit & KV-Cache Fixes
- **Removed every simulated frontend animation**: Eliminated all `Math.random()` visual pulses so every node activation, gradient stroke, phase indicator (`Forward → Loss → Backward → Update`), edge weight (`OV` `W_O @ W_V` and input-dependent SwiGLU Jacobian), and parameter delta (`||ΔW||`) reflects exact PyTorch tensor values.
- Fixed lock contention during inference (`_eval_lock` + shadow `_eval_model`) and implemented incremental KV-cached generation (`forward_cached`, verified within `2.235e-8` float32 tolerance vs. full forward).
- Implemented strict non-overlapping train/validation holdout splits (`WebDocument.val_tokens`) so `val_loss` strictly measures unseen text.

### Stage 4 — Deep Architecture Scaling (10 Blocks / 21 Hidden Layers) & 24/7 Service
- Expanded `InternetNetV2` from `3` blocks to **`L = 10` blocks (`96d · 4h · 10L`, 21 hidden neural columns + Input/Output = 23 columns, `1,117,344` params)**.
- Rebuilt the dashboard layout into a **full-window hero canvas** (`clamp(500px, calc(100vh - 285px), 840px)`) with click-to-pin neuron circuit tracing, residual highway arcs, adaptive compact labels, fullscreen `Expand/Collapse`, and a scrollable 3-column lower deck.
- Built [`run_forever.py`](./run_forever.py), [`start_fulltime.bat`](./start_fulltime.bat), and [`stop_fulltime.bat`](./stop_fulltime.bat) + atomic checkpoint persistence (`checkpoints/webnet_v2.pt` written via `.tmp` + `os.replace`) so training survives restarts continuously.

### Stage 5 — Dual-Stack Localhost Fix & World-Class Mechanistic Observatory
- **Root cause fix for `localhost` `ERR_CONNECTION_REFUSED`**: On Windows, `localhost` resolves to `::1` first before `127.0.0.1`, while Uvicorn bound only `127.0.0.1`. Switched `server_v2.py` to `host="localhost"` (verified listening on both `[::1]:8000` and `127.0.0.1:8000` HTTP & WebSocket).
- **Real ML Interpretability Upgrades**:
  - **Decoupled Weight Decay** (`0.04` on 2D matrices, `0.0` on norms/embeddings) with legacy single-group optimizer state migration.
  - **Z-Loss Regularization** (`1e-4 · logsumexp(logits)²`) + pre-clip global gradient norm (`||∇||`) & clipping rate (`clip %`), AdamW second-moment RMS (`√v`), activation zero-band sparsity (`% |act| < 0.05`), and real throughput (`tok/s`).
  - **Logit Lens**: Intermediate layer predictions projected across `Emb → Block 1 .. Block 10 → Final`.
  - **2D SVD Token Embeddings**: Live SVD/PCA of the `98 × 96` vocabulary matrix with active context/prediction trajectory.
  - **Deterministic Multi-Domain Validation & Best Checkpoint Auto-Save**: Tracks unseen tails across `Science & AI`, `Encyclopedia`, `Code & Tech`, and `Literature` (`webnet_v2_best.pt`).
  - **Data Hygiene**: URL normalization, SHA-256 hash deduplication, and 5-word shingle Jaccard (`>= 0.72`) near-duplicate rejection.

### Stage 6 — 4 Real Applied Utilities (`archive_db.py`, `utility_suite.py`, `lora_engine.py`)
Added the **Applied Tools** 2×2 workbench mode alongside the **Observatory**:
1. **Curated RAG + Native PyTorch LoRA (`lora_engine.py`)**: Injected trainable rank-8 `LoRALinear` adapters (`921,600` params) into `HuggingFaceTB/SmolLM2-135M-Instruct` (`134.5M` frozen base params) with grounded SQLite citations and offline cached weight loading.
2. **Permanent SQLite FTS5 Archive & Topic Digest (`archive_db.py`)**: Persists every deduplicated document beyond the 120-doc training ring buffer with BM25 FTS5 search + TF-IDF cosine reranking and keyword digests.
3. **Perplexity Anomaly Scorer & 32-bit Arithmetic Codec (`utility_suite.py`)**: Flags out-of-distribution/corrupted lines using sliding cross-entropy loss (`~8.7–9.4 bpc` anomalies vs `~1.6–3.7 bpc` prose) and performs genuine reversible 32-bit range coding (`86 B → 21 B` vs `zlib -9` `78 B`, `exact = True`).
4. **Safe Local Notes/Code Indexer & Ghost Autocomplete (`utility_suite.py`)**: Indexes clean text/code directories safely and drives inline `Tab`-accept suggestions.

### Stage 7 — Lossless `ctx96 → ctx768` Expansion & Proof-of-Learning Verification
- Benchmarked real archive document lengths (`median = 1,541 chars`, `91.9% >= 768 chars`) and CPU forward+backward step speeds across `CTX = 256..1024`.
- Expanded `InternetNetV2.CTX` **8× (`96 → 768` characters)** using **NTK RoPE (`base = 100,000`)**, document packing for shorter articles, `batch_size = 2` (`1,536 tokens/step`), and buffer-stripping checkpoint migration preserving all `22,924+` trained steps cleanly.
- Expanded `SmolLM2-135M` LoRA training to `512` tokens and RAG retrieval context to `2,048` tokens.
- Verified quantitative learning at step `23,220`: cross-entropy loss improved from `4.584` (untrained baseline, `2.2%` acc, `ppl 97.9`) to **`1.138`** (`63.0%` acc, `ppl 3.12`) on clean unseen prose while degrading to **`5.415`** (`ppl 224.77`, `8.4%` acc) on shuffled characters.
- Latest milestone state exported cleanly to [`docs/training_snapshot.json`](./docs/training_snapshot.json) (`step 23,455`, `18.3M` tokens seen, `964` archived documents).
