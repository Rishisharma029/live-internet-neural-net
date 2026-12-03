"""
utility_suite.py — Applied Utilities Powered by Trained WebNet EMA Weights.

1. Perplexity & Anomaly Scorer (`score_text`):
   Uses real cross-entropy loss across sliding windows to detect corrupted lines,
   non-English/gibberish text, spam, or out-of-distribution text segments.
2. Exact Lossless Neural Arithmetic Codec (`neural_compress` / `neural_decompress`):
   Genuine 32-bit Witten-Neal-Cleary range coder driven by WebNet's EMA softmax
   CDFs with guaranteed bit-for-bit lossless roundtrip vs UTF-8 and zlib-9.
3. Safe Local Notes/Codebase Indexer (`ingest_local_directory`):
   Indexes user-specified local text/code/markdown files safely into both SQLite
   archive and live training corpus, excluding secrets, binaries, and build dirs.
4. Fast Inline Ghost-Text Autocomplete (`fast_complete`):
   Uses WebNet's KV-cached forward pass (~10-20ms) for zero-cloud completions.
"""

from __future__ import annotations

import base64
import math
import os
import struct
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F

from brain_v2 import ITOS, STOI, VOCAB_SIZE, clean_text, display_char, encode

# ---------------------------------------------------------------------------
# 1. Perplexity & Anomaly Scorer
# ---------------------------------------------------------------------------


def score_text(trainer, raw_text: str) -> dict:
    cleaned = clean_text(raw_text)
    if len(cleaned) < 8:
        return {"ok": False, "error": "Enter at least 8 printable characters to score."}
    cleaned = cleaned[:4000]
    ids = encode(cleaned)
    if len(ids) < 2:
        return {"ok": False, "error": "Text too short after normalization."}

    with trainer.lock:
        ema_snap = {n: t.clone() for n, t in trainer.ema.shadow.items()}
        baseline_val = trainer.val_loss
        cur_step = trainer.step

    ctx_len = trainer.ctx_len
    tok_losses: list[float] = []
    hits = 0

    with trainer._eval_lock:
        model = trainer._eval_model
        for n, p in model.named_parameters():
            if n in ema_snap:
                p.data.copy_(ema_snap[n])
        model.eval()

        # Score token-by-token cleanly in sliding strided windows (guaranteed aligned per token)
        with torch.no_grad():
            # First prefix chunk [0 .. min(N, ctx_len + 1)]
            n_tok = len(ids)
            pos = 0
            while pos < n_tok - 1:
                if pos == 0:
                    end = min(n_tok, ctx_len + 1)
                    x = torch.tensor([ids[: end - 1]], dtype=torch.long)
                    y = torch.tensor([ids[1:end]], dtype=torch.long)
                    logits, _ = model(x, capture=False)
                    ce = F.cross_entropy(logits[0], y[0], reduction="none")
                    preds = logits[0].argmax(dim=-1)
                    tok_losses.extend(float(v) for v in ce.tolist())
                    hits += int((preds == y[0]).sum().item())
                    pos = end - 1
                else:
                    win_start = max(0, pos - ctx_len + 1)
                    end = min(n_tok, win_start + ctx_len + 1)
                    new_cnt = (end - 1) - pos
                    if new_cnt <= 0:
                        break
                    x = torch.tensor([ids[win_start : end - 1]], dtype=torch.long)
                    y = torch.tensor([ids[win_start + 1 : end]], dtype=torch.long)
                    logits, _ = model(x, capture=False)
                    logits_new = logits[0, -new_cnt:]
                    y_new = y[0, -new_cnt:]
                    ce = F.cross_entropy(logits_new, y_new, reduction="none")
                    tok_losses.extend(float(v) for v in ce.tolist())
                    hits += int((logits_new.argmax(dim=-1) == y_new).sum().item())
                    pos = end - 1

    mean_loss = sum(tok_losses) / max(1, len(tok_losses))
    mean_bpc = mean_loss / math.log(2.0)
    ppl = math.exp(min(mean_loss, 12.0))
    acc = (hits / max(1, len(tok_losses))) * 100.0
    ref_loss = baseline_val or 2.0

    if mean_loss <= ref_loss + 0.65:
        verdict = "clean-in-domain"
    elif mean_loss <= ref_loss + 1.75:
        verdict = "novel-or-mixed"
    else:
        verdict = "high-perplexity-anomaly"

    # Line / segment anomaly breakdown (map character spans cleanly to tok_losses offsets)
    lines = cleaned.splitlines()
    segments: list[dict] = []
    offset = 0
    for idx, line in enumerate(lines, start=1):
        line_len = len(line)
        if line_len >= 6 and offset < len(tok_losses):
            end_off = min(len(tok_losses), offset + line_len - 1)
            sl = tok_losses[max(0, offset) : max(offset + 1, end_off)]
            seg_loss = sum(sl) / max(1, len(sl))
            seg_bpc = seg_loss / math.log(2.0)
            segments.append({
                "line": idx,
                "text": line[:120],
                "loss": round(seg_loss, 3),
                "bpc": round(seg_bpc, 2),
                "ppl": round(math.exp(min(seg_loss, 10.0)), 1),
                "anomaly": seg_loss > ref_loss + 1.5,
            })
        offset += line_len + 1  # +1 for '\n'
    segments.sort(key=lambda s: s["loss"], reverse=True)

    # Top-8 highest surprise tokens
    surprises: list[dict] = []
    for i, lv in enumerate(tok_losses):
        ch_idx = i + 1
        ctx_snip = cleaned[max(0, ch_idx - 16) : ch_idx]
        surprises.append({
            "pos": ch_idx,
            "char": display_char(ids[ch_idx]),
            "ctx": ctx_snip,
            "loss": round(lv, 2),
            "prob_pct": round(math.exp(-lv) * 100.0, 2),
        })
    surprises.sort(key=lambda s: s["loss"], reverse=True)

    return {
        "ok": True,
        "chars": len(cleaned),
        "step": cur_step,
        "mean_loss": round(mean_loss, 3),
        "bpc": round(mean_bpc, 3),
        "perplexity": round(ppl, 2),
        "acc_pct": round(acc, 1),
        "baseline_val_loss": round(ref_loss, 3),
        "verdict": verdict,
        "segments": segments[:10],
        "outliers": surprises[:8],
    }


# ---------------------------------------------------------------------------
# 2. Exact 32-bit Lossless Neural Arithmetic Compressor / Decompressor
# ---------------------------------------------------------------------------

_BITS = 32
_FULL = 1 << _BITS
_HALF = 1 << (_BITS - 1)
_QUARTER = 1 << (_BITS - 2)
_THREE_Q = 3 * _QUARTER
_MASK = _FULL - 1
_FREQ_SCALE = 16384


def _build_cdf(probs_t: torch.Tensor) -> tuple[list[int], int]:
    """Quantize softmax probs strictly to integer counts >= 1 so decoding is 100% lossless."""
    scaled = (probs_t * _FREQ_SCALE).tolist()
    counts = [max(1, int(round(v))) for v in scaled]
    cum = [0] * (len(counts) + 1)
    s = 0
    for i, c in enumerate(counts):
        s += c
        cum[i + 1] = s
    return cum, s


class _BitWriter:
    def __init__(self) -> None:
        self.out = bytearray()
        self.buf = 0
        self.nbits = 0

    def write_bit(self, bit: int) -> None:
        self.buf = (self.buf << 1) | (bit & 1)
        self.nbits += 1
        if self.nbits == 8:
            self.out.append(self.buf)
            self.buf = 0
            self.nbits = 0

    def finish(self) -> bytes:
        if self.nbits > 0:
            self.out.append(self.buf << (8 - self.nbits))
        return bytes(self.out)


class _BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.byte_idx = 0
        self.bit_idx = 8

    def read_bit(self) -> int:
        if self.bit_idx >= 8:
            if self.byte_idx >= len(self.data):
                return 0
            self.cur_byte = self.data[self.byte_idx]
            self.byte_idx += 1
            self.bit_idx = 0
        bit = (self.cur_byte >> (7 - self.bit_idx)) & 1
        self.bit_idx += 1
        return bit


def neural_compress(trainer, raw_text: str) -> dict:
    cleaned = clean_text(raw_text)[:420]
    if len(cleaned) < 12:
        return {"ok": False, "error": "Enter at least 12 characters to compress."}
    ids = encode(cleaned)
    n = len(ids)

    with trainer.lock:
        ema_snap = {k: t.clone() for k, t in trainer.ema.shadow.items()}
        cur_step = trainer.step

    ctx_len = trainer.ctx_len

    with trainer._eval_lock:
        model = trainer._eval_model
        for k, p in model.named_parameters():
            if k in ema_snap:
                p.data.copy_(ema_snap[k])
        model.eval()

        # Precompute deterministic encoder CDFs with KV-cache
        seed = STOI[" "]
        enc_cdfs: list[tuple[list[int], int]] = []
        kv_cache = None
        cur_id = seed
        hist: list[int] = [seed]
        with torch.no_grad():
            for sym in ids:
                if kv_cache is None or kv_cache[0][0].shape[2] >= ctx_len:
                    win = hist[-(ctx_len - 1):] if kv_cache is not None else hist[-ctx_len:]
                    x = torch.tensor([win], dtype=torch.long)
                    logits, kv_cache = model.forward_cached(x, kv_cache=None)
                else:
                    x = torch.tensor([[cur_id]], dtype=torch.long)
                    logits, kv_cache = model.forward_cached(x, kv_cache=kv_cache)
                probs = F.softmax(logits[0, -1].float(), dim=-1)
                enc_cdfs.append(_build_cdf(probs))
                cur_id = sym
                hist.append(sym)

        # Exact Witten-Neal-Cleary Range Encode
        bw = _BitWriter()
        low = 0
        high = _MASK
        pending = 0
        for sym, (cum, total) in zip(ids, enc_cdfs):
            rng = high - low + 1
            high = low + (rng * cum[sym + 1]) // total - 1
            low = low + (rng * cum[sym]) // total
            while True:
                if high < _HALF:
                    bw.write_bit(0)
                    for _ in range(pending):
                        bw.write_bit(1)
                    pending = 0
                elif low >= _HALF:
                    bw.write_bit(1)
                    for _ in range(pending):
                        bw.write_bit(0)
                    pending = 0
                    low -= _HALF
                    high -= _HALF
                elif low >= _QUARTER and high < _THREE_Q:
                    pending += 1
                    low -= _QUARTER
                    high -= _QUARTER
                else:
                    break
                low = (low << 1) & _MASK
                high = ((high << 1) | 1) & _MASK
        pending += 1
        if low < _QUARTER:
            bw.write_bit(0)
            for _ in range(pending):
                bw.write_bit(1)
        else:
            bw.write_bit(1)
            for _ in range(pending):
                bw.write_bit(0)
        bitstream = bw.finish()

        # Verify bit-exact lossless roundtrip using decoder driven solely by bitstream + model
        br = _BitReader(bitstream)
        code = 0
        for _ in range(_BITS):
            code = ((code << 1) | br.read_bit()) & _MASK

        low = 0
        high = _MASK
        dec_ids: list[int] = []
        dec_kv = None
        dec_cur = seed
        dec_hist = [seed]
        with torch.no_grad():
            for _ in range(n):
                if dec_kv is None or dec_kv[0][0].shape[2] >= ctx_len:
                    win = dec_hist[-(ctx_len - 1):] if dec_kv is not None else dec_hist[-ctx_len:]
                    x = torch.tensor([win], dtype=torch.long)
                    logits, dec_kv = model.forward_cached(x, kv_cache=None)
                else:
                    x = torch.tensor([[dec_cur]], dtype=torch.long)
                    logits, dec_kv = model.forward_cached(x, kv_cache=dec_kv)
                probs = F.softmax(logits[0, -1].float(), dim=-1)
                cum, total = _build_cdf(probs)

                rng = high - low + 1
                scaled_val = ((code - low + 1) * total - 1) // rng
                # Binary search symbol where cum[sym] <= scaled_val < cum[sym+1]
                lo_s, hi_s = 0, VOCAB_SIZE - 1
                while lo_s <= hi_s:
                    mid = (lo_s + hi_s) // 2
                    if cum[mid + 1] <= scaled_val:
                        lo_s = mid + 1
                    elif cum[mid] > scaled_val:
                        hi_s = mid - 1
                    else:
                        sym = mid
                        break
                else:
                    sym = max(0, min(VOCAB_SIZE - 1, lo_s))

                dec_ids.append(sym)
                dec_cur = sym
                dec_hist.append(sym)

                high = low + (rng * cum[sym + 1]) // total - 1
                low = low + (rng * cum[sym]) // total
                while True:
                    if high < _HALF:
                        pass
                    elif low >= _HALF:
                        low -= _HALF
                        high -= _HALF
                        code -= _HALF
                    elif low >= _QUARTER and high < _THREE_Q:
                        low -= _QUARTER
                        high -= _QUARTER
                        code -= _QUARTER
                    else:
                        break
                    low = (low << 1) & _MASK
                    high = ((high << 1) | 1) & _MASK
                    code = ((code << 1) | br.read_bit()) & _MASK

    reconstructed = "".join(ITOS.get(i, "") for i in dec_ids)
    exact_match = (reconstructed == cleaned)
    raw_bytes = len(cleaned.encode("utf-8"))
    zlib_bytes = len(zlib.compress(cleaned.encode("utf-8"), level=9))
    neural_payload_bytes = len(bitstream) + 4  # +4 bytes for uint32 original length header

    return {
        "ok": True,
        "step": cur_step,
        "chars": n,
        "raw_bytes": raw_bytes,
        "zlib_bytes": zlib_bytes,
        "neural_bytes": neural_payload_bytes,
        "neural_bpc": round((len(bitstream) * 8.0) / max(1, n), 3),
        "ratio_vs_raw_pct": round((neural_payload_bytes / max(1, raw_bytes)) * 100.0, 1),
        "vs_zlib": f"{neural_payload_bytes - zlib_bytes:+d} B vs zlib-9",
        "roundtrip_verified": exact_match,
        "payload_b64_preview": base64.b64encode(struct.pack(">I", n) + bitstream[:48]).decode("ascii"),
    }


# ---------------------------------------------------------------------------
# 3. Safe Local Code & Notes Directory Indexer
# ---------------------------------------------------------------------------

_ALLOWED_EXT = {".md", ".txt", ".py", ".rst", ".json", ".yaml", ".yml", ".ts", ".js", ".csv"}
_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", "checkpoints", "logs", ".gemini"}
_SECRET_NAMES = {".env", "id_rsa", "id_ed25519", "credentials.json", "secrets.json"}


def ingest_local_directory(corpus, crawler, dir_path: str, max_files: int = 35) -> dict:
    from code_eval import inspect_python_ast

    raw = dir_path.strip().strip('"').strip("'")
    if not raw:
        return {"ok": False, "error": "Provide a local folder path to index."}
    target = Path(raw).expanduser()
    try:
        target = target.resolve()
    except Exception:
        return {"ok": False, "error": "Invalid directory path."}
    if not target.exists() or not target.is_dir():
        return {"ok": False, "error": f"Directory not found: {target}"}

    files_scanned = 0
    ingested: list[dict] = []
    skipped = 0

    for root, dirs, files in os.walk(target):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")]
        for fname in sorted(files):
            if len(ingested) >= max_files:
                break
            lower = fname.lower()
            if lower in _SECRET_NAMES or lower.endswith((".pem", ".key", ".pfx", ".pt", ".sqlite", ".db")):
                skipped += 1
                continue
            fpath = Path(root) / fname
            if fpath.suffix.lower() not in _ALLOWED_EXT:
                continue
            files_scanned += 1
            try:
                if fpath.stat().st_size > 200_000 or fpath.stat().st_size < 120:
                    skipped += 1
                    continue
                content = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                skipped += 1
                continue

            url = f"local://{fpath.as_posix()}"
            rel_title = str(fpath.relative_to(target)) if fpath != target else fname
            sym_line = ""
            if fpath.suffix.lower() == ".py":
                info = inspect_python_ast(content)
                syms = info.get("classes", [])[:8] + info.get("functions", [])[:14]
                if syms:
                    sym_line = f"Symbols: {', '.join(syms)}\n"
            header = f"File: {rel_title}\nPath: {fpath.as_posix()}\n{sym_line}\n{content}"
            doc = corpus.add_document(url=url, title=f"Local: {rel_title}", source="local", raw_text=header)
            if doc:
                if hasattr(crawler, "source_counts"):
                    crawler.source_counts["local"] = crawler.source_counts.get("local", 0) + 1
                if hasattr(crawler, "_log"):
                    crawler._log("Local", f"Indexed {rel_title[:50]} ({len(doc.text)} chars)", url)
                ingested.append({"title": doc.title, "chars": len(doc.text), "quality": doc.quality})
            else:
                skipped += 1
        if len(ingested) >= max_files:
            break

    return {
        "ok": True,
        "directory": str(target),
        "scanned": files_scanned,
        "ingested_count": len(ingested),
        "skipped": skipped,
        "files": ingested[:15],
    }


def analyze_code(trainer, raw_code: str, tests_code: str = "") -> dict:
    """Run combined Python AST inspection, isolated test execution, and WebNet anomaly scoring."""
    from code_eval import verify_python_code

    ver = verify_python_code(raw_code, tests_code=tests_code)
    sc = score_text(trainer, raw_code) if len((raw_code or "").strip()) >= 8 else {"ok": False}
    return {"ok": True, "verification": ver, "perplexity_score": sc}


# ---------------------------------------------------------------------------
# 4. Fast Private Inline Autocomplete
# ---------------------------------------------------------------------------

def fast_complete(trainer, prefix: str, max_chars: int = 48, greedy: bool = True) -> dict:
    cleaned = clean_text(prefix)
    if not cleaned:
        return {"ok": True, "completion": "", "ms": 0.0, "engine": "webnet-1.1m"}
    import time
    t0 = time.perf_counter()
    with trainer.lock:
        ema_snap = {k: t.clone() for k, t in trainer.ema.shadow.items()}
        cur_step = trainer.step

    with trainer._eval_lock:
        model = trainer._eval_model
        for k, p in model.named_parameters():
            if k in ema_snap:
                p.data.copy_(ema_snap[k])
        out = model.generate(
            cleaned[-trainer.ctx_len :],
            max_new_tokens=max_chars,
            temperature=0.35 if not greedy else 0.2,
            top_p=0.90,
            top_k=24,
            rep_penalty=1.15,
            greedy=greedy,
        )
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    assert isinstance(out, str)
    return {
        "ok": True,
        "completion": out,
        "ms": ms,
        "step": cur_step,
        "engine": "webnet-1.1m",
    }
