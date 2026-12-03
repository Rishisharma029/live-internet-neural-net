"""
brain_v2.py — Advanced Neural Language Model with Professional Training

Upgrades over v1:
  Architecture:  RMSNorm · SwiGLU · RoPE · 128-dim 3-layer Transformer (~550K params)
  Training:      Cosine LR warmup/decay · gradient accumulation · grad clipping
  Sampling:      Nucleus (top-p) + top-k + repetition penalty
  Weights:       EMA shadow copy for stable generation
  Data:          Quality-filtered curated sources (see curated.py)
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import re
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Vocabulary: 98-token printable ASCII + control chars  (unchanged for compat)
# ---------------------------------------------------------------------------
CHARS = ["\x00", "\n", "\t"] + [chr(i) for i in range(32, 127)]
STOI  = {ch: i for i, ch in enumerate(CHARS)}
ITOS  = {i: ch for i, ch in enumerate(CHARS)}
VOCAB_SIZE = len(CHARS)   # 98

VIS_STRIDE = 6
VIS_INDICES = list(range(0, 96, VIS_STRIDE))   # 16 visible neurons per layer

PUNCT_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
})


def clean_text(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw).translate(PUNCT_MAP)
    # Keep only printable ASCII + newlines/tabs
    text = re.sub(r"[^\x09\x0a\x20-\x7e]+", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def encode(text: str) -> list[int]:
    return [STOI.get(ch, 0) for ch in text]


def display_char(idx: int) -> str:
    ch = ITOS.get(idx, "?")
    if ch == "\n":
        return "\\n"
    if ch == "\t":
        return "\\t"
    if ch == "\x00":
        return "<unk>"
    if ch == " ":
        return "space"
    return ch


# ---------------------------------------------------------------------------
# Quality filter (used by curated.py and corpus)
# ---------------------------------------------------------------------------
_COMMON_EN = set(
    "the and a of to in is it was for on are with as at be this have from or "
    "one had by but not what all were they we when your can said there use "
    "each which she do how their if will up other about out many then them "
    "these so some her would make like him into has look more go see way "
    "could no come its over think also back after use two new want any give "
    "day most us".split()
)


_CODE_MARKERS_RE = re.compile(
    r"(?:^\s*(?:def|async\s+def|class|import|from\s+\w+\s+import|function|export\s+(?:default\s+)?function|"
    r"interface\s+\w+|type\s+\w+\s*=|fn\s+\w+|pub\s+fn|struct\s+\w+|impl\s+\w+|SELECT\s+.+\s+FROM|"
    r"CREATE\s+TABLE|package\s+\w+|func\s+\w+)\b)",
    re.MULTILINE,
)


def _code_quality_breakdown(text: str, source: str = "") -> dict | None:
    """Detect real programming/markup source files so valid code is never dropped as non-English prose."""
    import ast as _ast

    n = len(text)
    if n < 120:
        return None
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 4:
        return None
    marker_hits = len(_CODE_MARKERS_RE.findall(text))
    sym_chars = sum(c in "{}()[];:=<>+-*/_." for c in text)
    sym_ratio = sym_chars / max(1, n)
    is_code_src = source in ("github", "local", "stackexchange")
    if marker_hits < (1 if is_code_src else 2) and not (is_code_src and sym_ratio >= 0.06 and marker_hits >= 1):
        return None

    # Bonus if valid Python AST parses cleanly (strip optional File/Title header lines if present)
    ast_ok = False
    code_body = text
    if lines[0].startswith(("File: ", "Title: ")) and "\n\n" in text:
        code_body = text.split("\n\n", 1)[1]
    if "def " in code_body or "class " in code_body or "import " in code_body:
        try:
            _ast.parse(code_body)
            ast_ok = True
        except SyntaxError:
            ast_ok = False

    alpha_ratio = sum(c.isalpha() for c in text) / max(1, n)
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,32}", text)
    if len(tokens) < 12:
        return None
    richness = min(1.0, len(set(tokens)) / (len(tokens) ** 0.72) * 0.34)
    base = 0.52 + min(0.24, marker_hits * 0.03) + (0.14 if ast_ok else 0.0) + min(0.10, richness * 0.12)
    score = round(max(0.45, min(0.98, base)), 4)
    return {
        "score": score,
        "alpha_ratio": round(alpha_ratio, 3),
        "en_ratio": 0.0,
        "richness": round(richness, 3),
        "chars": n,
        "is_code": True,
        "ast_valid": ast_ok,
    }


def quality_breakdown(text: str, source: str = "") -> dict:
    """Detailed non-simulated quality decomposition for curated prose & source-code filtering."""
    code_qb = _code_quality_breakdown(text, source=source)
    if code_qb is not None:
        return code_qb

    n = len(text)
    if n < 300:
        return {"score": 0.0, "alpha_ratio": 0.0, "en_ratio": 0.0, "richness": 0.0, "chars": n}
    alpha_ratio = sum(c.isalpha() for c in text) / max(1, n)
    if alpha_ratio < 0.42:
        return {"score": 0.0, "alpha_ratio": round(alpha_ratio, 3), "en_ratio": 0.0, "richness": 0.0, "chars": n}
    words = re.findall(r"\b[a-z]+\b", text.lower())
    if len(words) < 20:
        return {"score": 0.0, "alpha_ratio": round(alpha_ratio, 3), "en_ratio": 0.0, "richness": 0.0, "chars": n}
    en_ratio = sum(1 for w in words if w in _COMMON_EN) / max(1, len(words))
    if en_ratio < 0.07:
        return {"score": 0.0, "alpha_ratio": round(alpha_ratio, 3), "en_ratio": round(en_ratio, 3), "richness": 0.0, "chars": n}
    richness = min(1.0, len(set(words)) / (len(words) ** 0.72) * 0.32)
    score = round(min(1.0, alpha_ratio * richness * 1.15), 4)
    return {
        "score": score,
        "alpha_ratio": round(alpha_ratio, 3),
        "en_ratio": round(en_ratio, 3),
        "richness": round(richness, 3),
        "chars": n,
    }


def quality_score(text: str, source: str = "") -> float:
    """Return 0.0 (reject) or 0.0-1.0 (quality) for a cleaned text or code string."""
    return quality_breakdown(text, source=source)["score"]


# ---------------------------------------------------------------------------
# Building blocks: RMSNorm · SwiGLU · RoPE · Causal Attention
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization — faster than LayerNorm (Llama-style)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class SwiGLU(nn.Module):
    """SwiGLU feed-forward: SiLU(W1·x) ⊗ W2·x → W3  (better than GELU by ~5-8%)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        # 8/3 × dim hidden, rounded to nearest 64 for efficiency
        hidden = (int(dim * 8 / 3) + 63) // 64 * 64
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.value = nn.Linear(dim, hidden, bias=False)
        self.proj  = nn.Linear(hidden, dim,    bias=False)
        self.last_gate: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, capture: bool = False) -> torch.Tensor:
        g = F.silu(self.gate(x))
        if capture:
            self.last_gate = g[0, -1].detach()
        return self.proj(g * self.value(x))


def _build_rope_cache(head_dim: int, max_len: int, base: float = 100000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute RoPE cos/sin table of shape [max_len, head_dim/2]."""
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos   = torch.arange(max_len).float()
    freqs = torch.outer(pos, theta)        # [T, D/2]
    return torch.cos(freqs), torch.sin(freqs)   # each [T, D/2]


def _apply_rope(q: torch.Tensor, k: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor,
                offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings with positional offset. q,k: [B, H, T, D]."""
    T = q.shape[2]
    c = cos[offset : offset + T].unsqueeze(0).unsqueeze(0)   # [1, 1, T, D/2]
    s = sin[offset : offset + T].unsqueeze(0).unsqueeze(0)
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    q_rot = torch.cat([q1 * c - q2 * s, q1 * s + q2 * c], dim=-1)
    k_rot = torch.cat([k1 * c - k2 * s, k1 * s + k2 * c], dim=-1)
    return q_rot, k_rot


class CausalAttentionV2(nn.Module):
    """Multi-head causal self-attention with RoPE and inspectable attention maps."""

    def __init__(self, dim: int, n_heads: int, ctx_len: int) -> None:
        super().__init__()
        self.n_heads  = n_heads
        self.head_dim = dim // n_heads
        self.qkv  = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim,     bias=False)

        rope_cos, rope_sin = _build_rope_cache(self.head_dim, ctx_len)
        self.register_buffer("rope_cos", rope_cos)
        self.register_buffer("rope_sin", rope_sin)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(ctx_len, ctx_len, dtype=torch.bool)).view(1, 1, ctx_len, ctx_len),
        )
        self.last_attn: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        capture: bool = False,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        offset = past_kv[0].shape[2] if past_kv is not None else 0
        q, k = _apply_rope(q, k, self.rope_cos, self.rope_sin, offset=offset)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if past_kv is None:
            scores = scores.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        elif T > 1:
            total_k = k.shape[2]
            scores = scores.masked_fill(~self.mask[:, :, offset : offset + T, :total_k], float("-inf"))

        att = F.softmax(scores, dim=-1)
        if capture:
            self.last_attn = att[0].detach()
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
        out = self.proj(y)
        if return_kv:
            return out, (k, v)
        return out


class TransformerBlockV2(nn.Module):
    """Pre-RMSNorm Transformer block: RMSNorm → Attention + RMSNorm → SwiGLU."""

    def __init__(self, dim: int, n_heads: int, ctx_len: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn  = CausalAttentionV2(dim, n_heads, ctx_len)
        self.norm2 = RMSNorm(dim)
        self.mlp   = SwiGLU(dim)

    def forward(
        self, x: torch.Tensor, capture: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a = x + self.attn(self.norm1(x), capture=capture)
        m = a + self.mlp(self.norm2(a), capture=capture)
        return m, a, m


# ---------------------------------------------------------------------------
# Main model: InternetNetV2
# ---------------------------------------------------------------------------

class InternetNetV2(nn.Module):
    """
    10-block deep causal Transformer trained online on curated internet text.
      dim=96 · heads=4 · blocks=10 (21 neural layers) · ctx=96 · vocab=98 · ~1.12M params
    Techniques: RoPE, SwiGLU, RMSNorm, weight-tied head, nucleus sampling.
    """

    D    = 96
    H    = 4
    L    = 10    # transformer blocks (21 hidden neural layers = 23 total columns)
    CTX  = 768

    @classmethod
    def arch_str(cls) -> str:
        return f"{cls.D}d · {cls.H}h · {cls.L}L · ctx{cls.CTX}"

    @classmethod
    def arch_core(cls) -> str:
        return f"{cls.D}d · {cls.H}h · {cls.L}L"

    def __init__(self) -> None:
        super().__init__()
        self.vocab_size = VOCAB_SIZE
        self.ctx_len    = self.CTX

        self.tok_emb = nn.Embedding(VOCAB_SIZE, self.D)
        # No positional embedding — handled by RoPE inside each attention layer
        self.blocks  = nn.ModuleList([
            TransformerBlockV2(self.D, self.H, self.CTX) for _ in range(self.L)
        ])
        self.norm_f  = RMSNorm(self.D)
        self.head    = nn.Linear(self.D, VOCAB_SIZE, bias=False)
        self.head.weight = self.tok_emb.weight   # weight tying

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02 / math.sqrt(2 * self.L))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    def forward(
        self, idx: torch.Tensor, capture: bool = False
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x    = self.tok_emb(idx)          # [B, T, D]
        taps: dict[str, torch.Tensor] = {}

        intermediates: list[torch.Tensor] = [x]
        for blk in self.blocks:
            x, a, m = blk(x, capture=capture)
            intermediates.extend([a, m])

        h      = self.norm_f(x)
        logits = self.head(h)

        if capture:
            keys = ["emb"]
            for bi in range(1, self.L + 1):
                keys.extend([f"attn{bi}", f"mlp{bi}"])
            keys.append("head_in")
            values = intermediates + [h]
            for k, v in zip(keys, values[: len(keys)]):
                taps[k] = v
                if v.requires_grad:
                    v.retain_grad()

        return logits, taps

    def forward_cached(
        self,
        idx: torch.Tensor,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Fast incremental KV-cached forward pass for generation."""
        x = self.tok_emb(idx)
        new_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        for bi, blk in enumerate(self.blocks):
            past = kv_cache[bi] if kv_cache is not None else None
            attn_out, kv = blk.attn(blk.norm1(x), capture=False, past_kv=past, return_kv=True)
            a = x + attn_out
            x = a + blk.mlp(blk.norm2(a), capture=False)
            new_cache.append(kv)
        return self.head(self.norm_f(x)), new_cache

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 160,
        temperature: float = 0.82,
        top_p: float = 0.92,
        top_k: int = 50,
        rep_penalty: float = 1.18,
        greedy: bool = False,
        return_trace: bool = False,
    ) -> str | tuple[str, list[dict]]:
        self.eval()
        ids = encode(clean_text(prompt) or " ")[-self.ctx_len:]
        idx = torch.tensor([ids], dtype=torch.long)
        generated: list[int] = []
        trace: list[dict] = []
        recent: deque[int] = deque(maxlen=48)
        recent.extend(ids)

        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        for _ in range(max_new_tokens):
            if kv_cache is None:
                logits, kv_cache = self.forward_cached(idx[:, -self.ctx_len:], kv_cache=None)
            elif kv_cache[0][0].shape[2] >= self.ctx_len:
                # Slide window cleanly by re-prefilling recent ctx_len - 1 tokens once
                logits, kv_cache = self.forward_cached(idx[:, -(self.ctx_len - 1):], kv_cache=None)
            else:
                logits, kv_cache = self.forward_cached(idx[:, -1:], kv_cache=kv_cache)

            raw_last = logits[:, -1, :].float()
            # Measure true un-penalized distribution for honest confidence telemetry
            base_probs = F.softmax(raw_last / max(temperature, 0.1 if not greedy else 1.0), dim=-1)
            ent_bits = float(-(base_probs * base_probs.clamp_min(1e-9).log2()).sum().item())
            greedy_id = int(raw_last.argmax(dim=-1).item())

            scaled = raw_last / max(temperature, 0.05)

            # Repetition penalty
            if rep_penalty != 1.0:
                for tok_id in set(recent):
                    scaled[0, tok_id] /= rep_penalty

            # Always suppress <UNK>
            scaled[0, 0] = float("-inf")

            if greedy or temperature <= 0.05:
                next_id = int(scaled.argmax(dim=-1).item())
            else:
                # Top-k filter
                if top_k > 0:
                    v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                    scaled[scaled < v[:, -1:]] = float("-inf")

                # Nucleus (top-p) filter
                probs      = F.softmax(scaled, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cum_p      = sorted_p.cumsum(dim=-1)
                remove     = cum_p - sorted_p > top_p
                sorted_p[remove] = 0.0
                sorted_p /= sorted_p.sum().clamp_min(1e-9)
                next_id = int(sorted_idx[0, torch.multinomial(sorted_p, 1)[0]].item())

            generated.append(next_id)
            recent.append(next_id)
            if return_trace:
                trace.append({
                    "char": ITOS.get(next_id, ""),
                    "disp": display_char(next_id),
                    "prob": round(float(base_probs[0, next_id].item()), 4),
                    "entropy": round(ent_bits, 2),
                    "greedy": display_char(greedy_id),
                })
            idx = torch.cat([idx, torch.tensor([[next_id]], dtype=torch.long)], dim=1)

        self.train()
        text = "".join(ITOS.get(i, "") for i in generated)
        if return_trace:
            return text, trace
        return text

    @torch.no_grad()
    def compute_logit_lens(self, taps: dict[str, torch.Tensor], target_id: int) -> list[dict]:
        """Project intermediate residual stream states via norm_f + tied head (mechanistic interpretability)."""
        probe_keys = [("emb", "Emb")]
        for bi in range(1, self.L + 1):
            probe_keys.append((f"mlp{bi}", f"Block {bi}"))
        probe_keys.append(("head_in", "Final"))

        rows: list[dict] = []
        for key, label in probe_keys:
            vec = taps.get(key)
            if vec is None:
                continue
            last_vec = vec[0, -1, :].detach()
            normed = last_vec if key == "head_in" else self.norm_f(last_vec.unsqueeze(0)).squeeze(0)
            logits = F.linear(normed, self.head.weight)
            probs = F.softmax(logits, dim=-1)
            top_vals, top_ids = torch.topk(probs, 5)
            tgt_prob = float(probs[target_id].item())
            # Exact rank of target_id (1-indexed)
            tgt_rank = int((probs > probs[target_id]).sum().item()) + 1
            entropy = float(-(probs * probs.clamp_min(1e-9).log2()).sum().item())
            rows.append({
                "key": key,
                "label": label,
                "top1_char": display_char(int(top_ids[0].item())),
                "top1_prob": round(float(top_vals[0].item()), 4),
                "target_prob": round(tgt_prob, 4),
                "target_rank": tgt_rank,
                "entropy": round(entropy, 2),
                "top5": [
                    {"char": display_char(int(tid)), "prob": round(float(pv), 4), "is_target": int(tid) == target_id}
                    for pv, tid in zip(top_vals, top_ids)
                ],
            })
        return rows

    @torch.no_grad()
    def compute_embedding_pca(self) -> dict:
        """Exact 2D SVD projection of learned 98x96 token embeddings."""
        w = self.tok_emb.weight.detach().float()
        wc = w - w.mean(dim=0, keepdim=True)
        u, s, _ = torch.linalg.svd(wc, full_matrices=False)
        coords = u[:, :2] * s[:2]
        total_var = float((s ** 2).sum().clamp_min(1e-9).item())
        var_ratio = [round(float((s[0] ** 2 / total_var).item()) * 100.0, 1),
                     round(float((s[1] ** 2 / total_var).item()) * 100.0, 1)]
        pts: list[dict] = []
        for i in range(self.vocab_size):
            ch = ITOS.get(i, "")
            if ch.islower():
                cat = "lower"
            elif ch.isupper():
                cat = "upper"
            elif ch.isdigit():
                cat = "digit"
            elif ch in (" ", "\n", "\t"):
                cat = "space"
            elif ch == "\x00":
                cat = "ctrl"
            else:
                cat = "punct"
            pts.append({
                "id": i,
                "char": display_char(i),
                "cat": cat,
                "x": round(float(coords[i, 0].item()), 4),
                "y": round(float(coords[i, 1].item()), 4),
            })
        return {"points": pts, "var_pct": var_ratio}


# ---------------------------------------------------------------------------
# EMA shadow weights — used for generation, training uses live weights
# ---------------------------------------------------------------------------

class EMAWeights:
    """Exponential moving average of model weights for more stable text generation."""

    def __init__(self, model: InternetNetV2, decay: float = 0.995) -> None:
        self.decay  = decay
        self.shadow = {n: p.data.clone() for n, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model: InternetNetV2) -> None:
        for name, param in model.named_parameters():
            self.shadow[name].mul_(self.decay).add_(param.data, alpha=1 - self.decay)

    def apply_to(self, model: InternetNetV2) -> None:
        for name, param in model.named_parameters():
            param.data.copy_(self.shadow[name])

    def restore(self, model: InternetNetV2, backup: dict[str, torch.Tensor]) -> None:
        for name, param in model.named_parameters():
            param.data.copy_(backup[name])


# ---------------------------------------------------------------------------
# LR Scheduler: linear warmup → cosine decay
# ---------------------------------------------------------------------------

def cosine_lr(step: int, warmup: int = 200, peak: float = 2.5e-3,
              min_lr: float = 2e-4, decay_steps: int = 15_000) -> float:
    if step == 0:
        return peak / warmup
    if step <= warmup:
        return peak * step / warmup
    if step >= decay_steps:
        return min_lr
    progress = (step - warmup) / (decay_steps - warmup)
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Web Corpus (same interface as v1, compatible with curated.py)
# ---------------------------------------------------------------------------

def _normalize_url(url: str) -> str:
    try:
        p = urlparse(url.strip())
        scheme = p.scheme.lower() or "https"
        netloc = p.netloc.lower()
        path = p.path.rstrip("/") or "/"
        query = f"?{p.query}" if p.query else ""
        return f"{scheme}://{netloc}{path}{query}"
    except Exception:
        return url.strip()


def _text_fingerprint(text: str) -> tuple[str, frozenset[str]]:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    digest = hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()[:24]
    words = re.findall(r"\b[a-z0-9]+\b", norm)[:220]
    shingles = (
        frozenset(" ".join(words[i : i + 5]) for i in range(len(words) - 4))
        if len(words) >= 12
        else frozenset()
    )
    return digest, shingles


DOMAIN_MAP = {
    "arxiv":         "Science & AI",
    "openalex":      "Science & AI",
    "europepmc":     "Science & AI",
    "wikipedia":     "Encyclopedia",
    "news":          "Encyclopedia",
    "github":        "Code & Tech",
    "stackexchange": "Code & Tech",
    "gutenberg":     "Literature",
    "user-url":      "Literature",
    "local":         "Code & Tech",
    "web":           "Encyclopedia",
    "grok-teacher":  "Science & AI",
}

_CODE_TECH_HINTS = (
    "github.", "stackoverflow.", "docs.python.org", "peps.python.org", "sqlite.org",
    "fastapi.", "rust-lang.org", "go.dev", "kubernetes.io", "postgresql.org", "redis.io",
    "duckdb.org", "clickhouse.", "llvm.org", "gcc.gnu.org", "developer.mozilla.org",
    "nodejs.org", "typescriptlang.org", "ziglang.org", "kernel.org", "git-scm.com",
    "docker.com", "nginx.org", "pydantic.dev", "python-httpx.org", "uvicorn.org",
    "lwn.net", "cloudflare.com", "simonwillison.net", "engineering.fb.com",
    "netflixtechblog.com", "martin.kleppmann", "jvns.ca", "thegreenplace.net",
    "danluu.com", "rachelbythebay.com", "stripe.com/blog", "dropbox.tech",
    "tailscale.com", "fly.io", "oxide.computer", "antirez.com", "aphyr.com",
    "fabiensanglard.net", "nullprogram.com", "drewdevault.com", "matklad.github.io",
    "dev.to", "lobste.rs", "news.ycombinator.com", "schneier.com", "krebsonsecurity",
    "portswigger.net", "owasp.org", "words.filippo.io", "rfc-editor.org", "ietf.org",
)
_SCIENCE_HINTS = (
    "pytorch.org", "lilianweng.github.io", "jalammar.github.io", "colah.github.io",
    "distill.pub", "huggingface.co", "bair.berkeley.edu", "openai.com", "deepmind.google",
    "anthropic.com", "ai.meta.com", "research.google", "nvidia.com", "fast.ai",
    "karpathy.github.io", "huyenchip.com", "sebastianraschka.com", "interconnects.ai",
    "transformer-circuits.pub", "eleuther.ai", "nasa.gov", "quantamagazine.org",
    "phys.org", "sciencedaily.com", "nature.com", "science.org", "cern", "ligo.",
    "elifesciences.org", "plos.org", "nih.gov", "biorxiv.org", "mit.edu", "stanford.edu",
)


def infer_macro_domain(source: str, url: str = "") -> str:
    """Classify a document into one of the 4 macro-domains using source and URL."""
    if source in ("web", "user-url") and url:
        low = url.lower()
        if any(h in low for h in _CODE_TECH_HINTS):
            return "Code & Tech"
        if any(h in low for h in _SCIENCE_HINTS):
            return "Science & AI"
        if any(h in low for h in ("plato.stanford", "iep.utm.edu", "gutenberg", "standardebooks", "poetryfoundation")):
            return "Literature"
    return DOMAIN_MAP.get(source, "Encyclopedia")


@dataclass
class WebDocument:
    doc_id:        int
    url:           str
    domain:        str
    title:         str
    source:        str
    text:          str
    tokens:        torch.Tensor
    fetched_at:    float
    val_tokens:    torch.Tensor | None = None
    quality:       float = 0.0
    q_detail:      dict  = field(default_factory=dict)
    content_hash:  str   = ""
    shingles:      frozenset[str] = field(default_factory=frozenset, repr=False)
    times_sampled: int   = 0
    is_val_only:   bool  = False
    published_at:  str   = ""
    license_name:  str   = ""
    last_loss:     float | None = None

    def summary(self) -> dict:
        return {
            "id":            self.doc_id,
            "url":           self.url,
            "domain":        self.domain,
            "title":         self.title,
            "source":        self.source,
            "chars":         len(self.text),
            "fetched_at":    self.fetched_at,
            "published_at":  self.published_at,
            "license":       self.license_name or "Unknown / Attribution-Required",
            "content_hash":  self.content_hash[:16],
            "times_sampled": self.times_sampled,
            "quality":       self.quality,
            "q_detail":      self.q_detail,
            "has_val":       self.val_tokens is not None,
            "is_val_only":   self.is_val_only,
            "preview":       self.text[:200],
        }


class WebCorpus:
    """Thread-safe rolling corpus with quality breakdown, exact/near deduplication, deterministic holdout, and balanced sampling."""

    def __init__(self, max_docs: int = 120) -> None:
        self.lock               = threading.Lock()
        self.docs: deque[WebDocument] = deque(maxlen=max_docs)
        self.visited_urls: set[str]   = set()
        self._visited_order: deque[str] = deque(maxlen=10_000)
        self._seen_hashes: set[str]   = set()
        self._hash_order: deque[str]  = deque(maxlen=2_500)
        self.next_id             = 1
        self.total_chars_crawled = 0
        self.total_pages_crawled = 0
        self.rejected_quality    = 0
        self.rejected_dup        = 0
        self._archive            = None
        self._benchmark_hashes: set[str] = set()
        self._benchmark_urls: set[str]   = set()
        self._domain_boosts: dict[str, float] = {
            "Science & AI": 1.0,
            "Encyclopedia": 1.0,
            "Code & Tech": 1.0,
            "Literature": 1.0,
        }

    def set_domain_boosts(self, domain_rows: list[dict]) -> dict[str, float]:
        """Boost training sampling frequency toward lagging benchmark domains."""
        losses = [float(r["loss"]) for r in domain_rows if r.get("loss") is not None]
        if not losses:
            return dict(self._domain_boosts)
        best = min(losses)
        with self.lock:
            for r in domain_rows:
                dom = r.get("domain")
                lv = r.get("loss")
                if dom and lv is not None:
                    gap = max(0.0, float(lv) - best)
                    self._domain_boosts[dom] = round(min(2.6, 1.0 + gap * 1.9), 2)
            return dict(self._domain_boosts)

    def set_archive(self, archive) -> None:
        self._archive = archive

    def set_benchmark_exclusions(self, hashes: set[str], urls: set[str]) -> None:
        with self.lock:
            self._benchmark_hashes = set(hashes)
            self._benchmark_urls = set(urls)

    def is_blocked(self, url: str) -> bool:
        if url in self._benchmark_urls or _normalize_url(url) in self._benchmark_urls:
            return True
        if self._archive is not None and hasattr(self._archive, "is_blocked"):
            return bool(self._archive.is_blocked(url))
        return False

    def remove_source(self, url: str | None = None, domain: str | None = None) -> int:
        """Immediately remove matching document(s) from active corpus & retraining queue."""
        dom_low = domain.lower().strip() if domain else ""
        u_norm = _normalize_url(url) if url else ""
        removed = 0
        with self.lock:
            kept: deque[WebDocument] = deque(maxlen=self.docs.maxlen)
            for d in self.docs:
                match = False
                if url and (d.url == url or _normalize_url(d.url) == u_norm):
                    match = True
                if dom_low and d.domain.lower() == dom_low:
                    match = True
                if match:
                    removed += 1
                    self.visited_urls.discard(d.url)
                    self.visited_urls.discard(_normalize_url(d.url))
                    self._seen_hashes.discard(d.content_hash)
                else:
                    kept.append(d)
            self.docs = kept
        return removed

    def add_document(
        self,
        url: str,
        title: str,
        source: str,
        raw_text: str,
        published_at: str = "",
        license_name: str = "",
    ) -> WebDocument | None:
        text = clean_text(raw_text)
        qb   = quality_breakdown(text, source=source)
        q    = qb["score"]
        if q == 0.0:
            if source == "local" and len(text) >= 120:
                q = 0.72
                qb = {"score": q, "alpha_ratio": qb["alpha_ratio"], "en_ratio": qb["en_ratio"], "richness": 0.7, "chars": len(text)}
            else:
                with self.lock:
                    self.rejected_quality += 1
                return None
        text = text[:14_000]
        ids  = encode(text)
        if len(ids) < 120:
            with self.lock:
                self.rejected_quality += 1
            return None

        norm_url = _normalize_url(url)
        digest, shingles = _text_fingerprint(text)
        domain = urlparse(url).netloc or source
        if self.is_blocked(url) or digest in self._benchmark_hashes:
            with self.lock:
                self.rejected_dup += 1
            return None
        # Strict validation isolation: ~1 in 7 long docs goes 100% to held-out validation only,
        # while remaining long docs use a non-overlapping tail slice so every domain is covered.
        is_val_only = len(ids) >= 700 and (int(digest[:8], 16) % 7 == 0)
        if is_val_only:
            train_tokens = torch.empty(0, dtype=torch.long)
            val_tokens   = torch.tensor(ids, dtype=torch.long)
        elif len(ids) >= 700:
            val_len      = max(136, min(InternetNetV2.CTX + 8, int(len(ids) * 0.16)))
            split_at     = len(ids) - val_len
            train_tokens = torch.tensor(ids[:split_at], dtype=torch.long)
            val_tokens   = torch.tensor(ids[split_at:], dtype=torch.long)
        else:
            train_tokens = torch.tensor(ids, dtype=torch.long)
            val_tokens   = None

        with self.lock:
            if url in self.visited_urls or norm_url in self.visited_urls:
                self.rejected_dup += 1
                return None
            if digest in self._seen_hashes:
                self.rejected_dup += 1
                return None
            if shingles:
                for prev in self.docs:
                    if prev.shingles:
                        inter = len(shingles & prev.shingles)
                        if inter and inter / max(1, len(shingles | prev.shingles)) >= 0.72:
                            self.rejected_dup += 1
                            return None

            doc = WebDocument(
                doc_id=self.next_id, url=url, domain=domain,
                title=title[:120] or domain, source=source,
                text=text, tokens=train_tokens, val_tokens=val_tokens,
                fetched_at=time.time(), quality=q, q_detail=qb,
                content_hash=digest, shingles=shingles,
                is_val_only=is_val_only,
                published_at=str(published_at or "")[:40],
                license_name=str(license_name or "")[:80],
            )
            self.next_id += 1
            if self.docs.maxlen and len(self.docs) >= self.docs.maxlen:
                self._evict_overrepresented_locked()
            self.docs.append(doc)
            if len(self._visited_order) == self._visited_order.maxlen:
                evicted = self._visited_order[0]
                self.visited_urls.discard(evicted)
            self._visited_order.append(norm_url)
            self.visited_urls.add(norm_url)
            self.visited_urls.add(url)
            if len(self._hash_order) == self._hash_order.maxlen:
                self._seen_hashes.discard(self._hash_order[0])
            self._hash_order.append(digest)
            self._seen_hashes.add(digest)
            self.total_chars_crawled += len(text)
            self.total_pages_crawled += 1
        if self._archive is not None:
            try:
                self._archive.upsert_document(
                    url=doc.url, domain=doc.domain, title=doc.title,
                    source=doc.source, text=doc.text, quality=doc.quality,
                    content_hash=doc.content_hash, fetched_at=doc.fetched_at,
                    published_at=doc.published_at, license_name=doc.license_name,
                )
            except Exception:
                pass
        return doc

    def _evict_overrepresented_locked(self) -> None:
        """Evict the oldest doc from the largest macro-domain to prevent rare-domain starvation."""
        if not self.docs:
            return
        counts: dict[str, int] = {}
        for d in self.docs:
            dom = infer_macro_domain(d.source, d.url)
            counts[dom] = counts.get(dom, 0) + 1
        top_dom = max(counts, key=counts.__getitem__)
        if len(counts) <= 1 or counts[top_dom] <= max(2, (self.docs.maxlen or len(self.docs)) // 5):
            self.docs.popleft()
            return
        for idx, d in enumerate(self.docs):
            if infer_macro_domain(d.source, d.url) == top_dom:
                del self.docs[idx]
                return
        self.docs.popleft()

    def domain_counts(self) -> dict[str, int]:
        counts = {k: 0 for k in ("Science & AI", "Encyclopedia", "Code & Tech", "Literature")}
        with self.lock:
            for d in self.docs:
                dom = infer_macro_domain(d.source, d.url)
                counts[dom] = counts.get(dom, 0) + 1
        return counts

    def replay_from_archive(self, rows: list[dict]) -> int:
        """Re-inject archived docs into WebCorpus when a domain drops out of the rolling buffer."""
        added = 0
        for row in rows:
            url = str(row.get("url") or "")
            raw_text = str(row.get("text") or "")
            if not url or not raw_text or self.is_blocked(url):
                continue
            with self.lock:
                if any(d.url == url or _normalize_url(d.url) == _normalize_url(url) for d in self.docs):
                    continue
                self.visited_urls.discard(url)
                self.visited_urls.discard(_normalize_url(url))
                text = clean_text(raw_text)[:14_000]
                digest, _ = _text_fingerprint(text)
                if digest in self._benchmark_hashes:
                    continue
                self._seen_hashes.discard(digest)
            doc = self.add_document(
                url=url,
                title=str(row.get("title") or url),
                source=str(row.get("source") or "web"),
                raw_text=raw_text,
            )
            if doc is not None:
                added += 1
        return added

    def sample_batch(
        self, batch_size: int, ctx_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, WebDocument] | None:
        with self.lock:
            if not self.docs:
                return None
            # Keep validation-only documents completely isolated from training batches
            docs_list = [d for d in self.docs if not d.is_val_only and len(d.tokens) > 0]
            if not docs_list:
                return None

        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        primary = docs_list[-1]
        recent  = docs_list[-min(6, len(docs_list)):]

        # Quality + anti-oversampling + domain boost + surprise-replay curriculum weights
        with self.lock:
            dom_boosts = dict(self._domain_boosts)

        def _surprise_factor(d: WebDocument) -> float:
            if d.last_loss is None:
                return 1.15  # slight exploration bonus for unmeasured docs
            if 1.1 <= d.last_loss <= 3.6:
                return min(1.55, 0.85 + 0.22 * d.last_loss)
            if d.last_loss < 0.75:
                return 0.75  # already well-learned; down-weight slightly
            return 0.90      # extreme outlier loss; avoid noise chasing

        weights = [
            (
                d.quality
                * dom_boosts.get(infer_macro_domain(d.source, d.url), 1.0)
                * _surprise_factor(d)
            )
            / math.sqrt(1.0 + 0.12 * d.times_sampled)
            for d in docs_list
        ]
        total_w = sum(weights) or 1.0
        probs   = [w / total_w for w in weights]
        sampled_docs: list[WebDocument] = []
        max_boost = max(dom_boosts.values()) if dom_boosts else 1.0

        for b in range(batch_size):
            if b == 0 and (max_boost < 1.35 or random.random() < 0.45):
                doc = primary
            elif random.random() < 0.35:
                doc = random.choice(recent)
            else:
                r = random.random()
                acc = 0.0
                doc = docs_list[-1]
                for d, p in zip(docs_list, probs):
                    acc += p
                    if r <= acc:
                        doc = d
                        break

            max_start = len(doc.tokens) - ctx_len - 1
            if max_start > 0:
                start = random.randint(0, max_start)
                chunk = doc.tokens[start: start + ctx_len + 1]
            else:
                # Document packing for shorter texts: concatenate with '\n\n' separator until >= ctx_len + 1
                sep = torch.tensor(encode("\n\n"), dtype=torch.long)
                parts = [doc.tokens]
                cur_len = len(doc.tokens)
                for _ in range(8):
                    if cur_len >= ctx_len + 1:
                        break
                    extra = random.choice(docs_list)
                    parts.extend([sep, extra.tokens])
                    cur_len += len(sep) + len(extra.tokens)
                if cur_len < ctx_len + 1:
                    continue
                joined = torch.cat(parts)
                chunk = joined[: ctx_len + 1]
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
            sampled_docs.append(doc)

        if not xs:
            return None
        with self.lock:
            for d in sampled_docs:
                d.times_sampled += 1
        return torch.stack(xs), torch.stack(ys), primary

    def compute_val_metrics(self, model: InternetNetV2, ctx_len: int) -> dict | None:
        """Deterministic validation metrics strictly on unseen held-out document tails."""
        with self.lock:
            pool = [d for d in self.docs if d.val_tokens is not None and len(d.val_tokens) >= 120]
        if not pool:
            return None
        # Deterministic subset of up to 8 most recent val-eligible docs
        docs = sorted(pool, key=lambda d: d.doc_id)[-8:]
        losses: list[float] = []
        accs: list[float] = []
        domain_stats: dict[str, dict] = {
            name: {"losses": [], "accs": [], "docs": 0}
            for name in ("Science & AI", "Encyclopedia", "Code & Tech", "Literature")
        }
        was_training = model.training
        model.eval()
        with torch.no_grad():
            for doc in docs:
                toks = doc.val_tokens
                assert toks is not None
                win = min(ctx_len, len(toks) - 1)
                avail = len(toks) - win - 1
                starts = sorted(set([0, max(0, avail // 2), max(0, avail)]))[:2 if avail > 0 else 1]
                doc_losses: list[float] = []
                doc_accs: list[float] = []
                for s in starts:
                    x = toks[s: s + win].unsqueeze(0)
                    y = toks[s + 1: s + win + 1].unsqueeze(0)
                    logits, _ = model(x, capture=False)
                    loss = F.cross_entropy(logits.view(-1, model.vocab_size), y.view(-1))
                    acc = float((logits.argmax(-1) == y).float().mean().item())
                    lv = float(loss.item())
                    losses.append(lv)
                    accs.append(acc)
                    doc_losses.append(lv)
                    doc_accs.append(acc)
                m_dom = infer_macro_domain(doc.source, doc.url)
                if m_dom in domain_stats:
                    domain_stats[m_dom]["docs"] += 1
                    domain_stats[m_dom]["losses"].extend(doc_losses)
                    domain_stats[m_dom]["accs"].extend(doc_accs)

            # Ensure all 4 macro-domains get checked across full pool if missing from recent 8
            for dom_name, dst in domain_stats.items():
                if dst["docs"] > 0:
                    continue
                extra = [d for d in pool if infer_macro_domain(d.source, d.url) == dom_name][-2:]
                for doc in extra:
                    toks = doc.val_tokens
                    assert toks is not None
                    win = min(ctx_len, len(toks) - 1)
                    x = toks[:win].unsqueeze(0)
                    y = toks[1:win + 1].unsqueeze(0)
                    logits, _ = model(x, capture=False)
                    lv = float(F.cross_entropy(logits.view(-1, model.vocab_size), y.view(-1)).item())
                    acc = float((logits.argmax(-1) == y).float().mean().item())
                    dst["docs"] += 1
                    dst["losses"].append(lv)
                    dst["accs"].append(acc)

        if was_training:
            model.train()
        if not losses:
            return None
        mean_l = sum(losses) / len(losses)
        mean_a = sum(accs) / len(accs)
        domains_out: list[dict] = []
        for dom_name in ("Science & AI", "Encyclopedia", "Code & Tech", "Literature"):
            st = domain_stats[dom_name]
            if st["losses"]:
                dl = sum(st["losses"]) / len(st["losses"])
                da = sum(st["accs"]) / len(st["accs"])
                domains_out.append({
                    "domain": dom_name,
                    "docs": st["docs"],
                    "loss": round(dl, 3),
                    "bpc": round(dl / math.log(2), 3),
                    "ppl": round(math.exp(min(dl, 10.0)), 1),
                    "acc": round(da * 100.0, 1),
                })
            else:
                domains_out.append({"domain": dom_name, "docs": 0, "loss": None, "bpc": None, "ppl": None, "acc": None})
        return {
            "val_loss": round(mean_l, 4),
            "val_bpc":  round(mean_l / math.log(2), 3),
            "val_ppl":  round(math.exp(min(mean_l, 10.0)), 2),
            "val_acc":  round(mean_a * 100.0, 1),
            "val_docs": len(pool),
            "domains":  domains_out,
        }

    def snapshot_docs(self, limit: int = 24) -> list[dict]:
        with self.lock:
            return [d.summary() for d in reversed(list(self.docs)[-limit:])]

    def clear(self) -> None:
        with self.lock:
            self.docs.clear()
            self.visited_urls.clear()
            self._visited_order.clear()
            self._seen_hashes.clear()
            self._hash_order.clear()
            self.total_chars_crawled = 0
            self.total_pages_crawled = 0
            self.rejected_quality = 0
            self.rejected_dup = 0

    def export_state(self) -> dict:
        with self.lock:
            return {
                "next_id":          self.next_id,
                "total_chars":      self.total_chars_crawled,
                "total_pages":      self.total_pages_crawled,
                "rejected_quality": self.rejected_quality,
                "rejected_dup":     self.rejected_dup,
                "visited":          list(self._visited_order)[-3000:],
                "docs": [
                    {
                        "id": d.doc_id, "url": d.url, "domain": d.domain,
                        "title": d.title, "source": d.source, "text": d.text,
                        "fetched_at": d.fetched_at, "quality": d.quality,
                        "q_detail": d.q_detail,
                        "times_sampled": d.times_sampled,
                        "is_val_only": d.is_val_only,
                        "published_at": d.published_at,
                        "license_name": d.license_name,
                    }
                    for d in self.docs
                ],
            }

    def load_state(self, state: dict) -> None:
        with self.lock:
            self.docs.clear()
            self.visited_urls.clear()
            self._visited_order.clear()
            self._seen_hashes.clear()
            self._hash_order.clear()
            self.next_id = int(state.get("next_id", 1))
            self.total_chars_crawled = int(state.get("total_chars", 0))
            self.total_pages_crawled = int(state.get("total_pages", 0))
            self.rejected_quality = int(state.get("rejected_quality", 0))
            self.rejected_dup = int(state.get("rejected_dup", 0))
            for u in state.get("visited", []):
                self._visited_order.append(u)
                self.visited_urls.add(u)
            for raw in state.get("docs", []):
                text = raw["text"]
                ids = encode(text)
                if len(ids) < 120:
                    continue
                digest, shingles = _text_fingerprint(text)
                is_val_only = bool(raw.get("is_val_only", False)) and len(ids) >= 700
                if is_val_only:
                    tr = torch.empty(0, dtype=torch.long)
                    vl = torch.tensor(ids, dtype=torch.long)
                elif len(ids) >= 700:
                    val_len  = max(136, min(InternetNetV2.CTX + 8, int(len(ids) * 0.16)))
                    split_at = len(ids) - val_len
                    tr = torch.tensor(ids[:split_at], dtype=torch.long)
                    vl = torch.tensor(ids[split_at:], dtype=torch.long)
                else:
                    tr = torch.tensor(ids, dtype=torch.long)
                    vl = None
                if digest not in self._seen_hashes:
                    self._hash_order.append(digest)
                    self._seen_hashes.add(digest)
                qb = raw.get("q_detail") or quality_breakdown(text)
                self.docs.append(WebDocument(
                    doc_id=int(raw["id"]), url=raw["url"], domain=raw["domain"],
                    title=raw["title"], source=raw["source"], text=text,
                    tokens=tr, val_tokens=vl, fetched_at=float(raw["fetched_at"]),
                    quality=float(raw.get("quality", 0.5)), q_detail=qb,
                    content_hash=digest, shingles=shingles,
                    times_sampled=int(raw.get("times_sampled", 0)),
                    is_val_only=is_val_only,
                    published_at=str(raw.get("published_at", "")),
                    license_name=str(raw.get("license_name", "")),
                ))


# ---------------------------------------------------------------------------
# LiveTrainer V2 — gradient accumulation, LR schedule, EMA, telemetry
# ---------------------------------------------------------------------------

@dataclass
class LiveTrainerV2:
    corpus:    WebCorpus
    crawler:   object   # CuratedCrawler from curated.py
    model:     InternetNetV2 = field(default_factory=InternetNetV2)
    lock:      threading.Lock = field(default_factory=threading.Lock)
    benchmark: object | None = None  # FixedBenchmarkSuite from benchmark_eval.py

    @staticmethod
    def _make_optimizer(model: InternetNetV2, lr: float) -> torch.optim.AdamW:
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2 and name not in ("tok_emb.weight", "head.weight"):
                decay.append(p)
            else:
                no_decay.append(p)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.04},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=(0.9, 0.95),
        )

    def __post_init__(self) -> None:
        self.ctx_len      = self.model.ctx_len
        self.batch_size   = 2 if self.ctx_len >= 512 else 8
        self.lr_scale     = 1.0
        self.grad_clip    = 1.25
        self.lr           = cosine_lr(0)
        self.optimizer    = self._make_optimizer(self.model, self.lr)
        self.ema          = EMAWeights(self.model, decay=0.996)

        self.running        = True
        self.speed_mode     = "live"      # step | slow | live | turbo
        self._step_evt      = threading.Event()
        self._stop_evt      = threading.Event()
        self._reset_gen     = 0
        self._eval_lock     = threading.Lock()
        self._eval_model    = InternetNetV2()
        self._eval_model.eval()
        self._val_inflight  = False
        self.checkpoint_path: Path | None = None
        self.best_checkpoint_path: Path | None = None

        self.step           = 0
        self.telemetry_seq  = 0
        self.tokens_seen    = 0
        self.ema_loss: float | None = None
        self.initial_loss: float | None = None
        self.ema_acc        = 0.0
        self.val_loss: float | None = None
        self.best_val_loss: float | None = None
        self.val_metrics: dict | None = None
        self.fixed_benchmark: dict | None = None
        self.regression_alert: dict = {"active": False, "severity": "ok", "message": "Benchmark stable"}
        if self.benchmark is not None:
            bh, bu = self.benchmark.exclusion_sets()
            self.corpus.set_benchmark_exclusions(bh, bu)
        self.last_step_ms   = 0.0
        self.ema_tok_s      = 0.0
        self.last_raw_grad_norm = 0.0
        self.ema_grad_norm  = 0.0
        self.clip_rate      = 0.0
        self.last_z_loss    = 0.0
        self.last_max_logit = 0.0
        self.last_saved_at  = 0.0
        self.last_saved_step = 0
        self._cached_pca: dict | None = None
        self._pca_step      = -999
        self.loss_history: deque[dict] = deque(maxlen=250)
        self.snapshots: deque[dict]    = deque(maxlen=30)
        self.latest_telemetry: dict | None = None
        self.active_prompt  = "The "
        self.latest_generation = ""
        self._thread: threading.Thread | None = None

    def set_checkpoint_path(self, path: Path) -> None:
        self.checkpoint_path = path
        self.best_checkpoint_path = path.with_name(f"{path.stem}_best{path.suffix}")

    def _build_checkpoint_payload(self) -> dict:
        return {
            "version":        4,
            "arch":           self.model.arch_str(),
            "model":          {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
            "optimizer":      self.optimizer.state_dict(),
            "ema":            {k: v.detach().cpu().clone() for k, v in self.ema.shadow.items()},
            "step":           self.step,
            "tokens_seen":    self.tokens_seen,
            "ema_loss":       self.ema_loss,
            "initial_loss":   self.initial_loss,
            "ema_acc":        self.ema_acc,
            "val_loss":       self.val_loss,
            "best_val_loss":  self.best_val_loss,
            "val_metrics":    self.val_metrics,
            "benchmark":      self.benchmark.export_state() if self.benchmark is not None else None,
            "lr":             self.lr,
            "lr_scale":       self.lr_scale,
            "ema_grad_norm":  self.ema_grad_norm,
            "clip_rate":      self.clip_rate,
            "loss_history":   list(self.loss_history),
            "snapshots":      list(self.snapshots),
            "corpus":         self.corpus.export_state(),
            "source_counts":  dict(getattr(self.crawler, "source_counts", {})),
        }

    def save_checkpoint(self, path: Path | None = None, mark_saved: bool = True) -> bool:
        target = path or self.checkpoint_path
        if target is None:
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            if self.step == 0 and self.corpus.total_pages_crawled == 0:
                return False
            payload = self._build_checkpoint_payload()
        tmp = target.with_suffix(".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, target)
        if mark_saved:
            self.last_saved_at = time.time()
            self.last_saved_step = self.step
        return True

    def _load_optimizer_compat(self, opt_state: dict) -> None:
        """Load AdamW state seamlessly across 1-group (v3) and 2-group decoupled (v4) checkpoints."""
        try:
            self.optimizer.load_state_dict(opt_state)
            return
        except ValueError:
            # Migrate old single-group integer-indexed state into new named param groups
            old_groups = opt_state.get("param_groups", [])
            old_state = opt_state.get("state", {})
            if len(old_groups) == 1:
                old_param_ids = old_groups[0].get("params", [])
                model_params = [p for p in self.model.parameters() if p.requires_grad]
                if len(old_param_ids) == len(model_params):
                    for old_id, p in zip(old_param_ids, model_params):
                        st = old_state.get(old_id)
                        if not st:
                            continue
                        cloned = {}
                        for k, v in st.items():
                            cloned[k] = v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
                        self.optimizer.state[p] = cloned

    def load_checkpoint(self, path: Path | None = None) -> bool:
        target = path or self.checkpoint_path
        if target is None or not target.exists():
            return False
        try:
            data = torch.load(target, map_location="cpu", weights_only=False)
            with self.lock:
                if "corpus" in data:
                    self.corpus.load_state(data["corpus"])
                if hasattr(self.crawler, "source_counts") and "source_counts" in data:
                    for k, v in data["source_counts"].items():
                        if k in self.crawler.source_counts:
                            self.crawler.source_counts[k] = int(v)
                saved_arch = str(data.get("arch", ""))
                same_full = saved_arch == self.model.arch_str()
                same_core = saved_arch.startswith(self.model.arch_core())
                if not same_full and not same_core:
                    return False
                if same_full:
                    self.model.load_state_dict(data["model"])
                else:
                    # Seamless RoPE context expansion: keep all learned weights, rebuild RoPE/mask buffers
                    filtered = {
                        k: v for k, v in data["model"].items()
                        if not k.endswith((".rope_cos", ".rope_sin", ".mask"))
                    }
                    self.model.load_state_dict(filtered, strict=False)
                if "optimizer" in data:
                    self._load_optimizer_compat(data["optimizer"])
                for k, v in data.get("ema", {}).items():
                    if k in self.ema.shadow:
                        self.ema.shadow[k].copy_(v)
                self.step           = int(data.get("step", 0))
                self.tokens_seen    = int(data.get("tokens_seen", 0))
                self.ema_loss       = data.get("ema_loss")
                self.initial_loss   = data.get("initial_loss")
                self.ema_acc        = float(data.get("ema_acc", 0.0))
                self.val_loss       = data.get("val_loss")
                self.best_val_loss  = data.get("best_val_loss", self.val_loss)
                self.val_metrics    = data.get("val_metrics")
                if self.benchmark is not None and data.get("benchmark"):
                    self.benchmark.load_state(data["benchmark"])
                    self.fixed_benchmark = self.benchmark.latest_result
                    self.regression_alert = self.benchmark.latest_alert
                    if self.fixed_benchmark and self.fixed_benchmark.get("domains"):
                        doms = self.fixed_benchmark["domains"]
                        self.corpus.set_domain_boosts(doms)
                        if hasattr(self.crawler, "set_domain_boosts"):
                            self.crawler.set_domain_boosts(doms)
                with self._eval_lock:
                    for n, p in self._eval_model.named_parameters():
                        if n in self.ema.shadow:
                            p.data.copy_(self.ema.shadow[n])
                self.lr_scale       = float(data.get("lr_scale", 1.0))
                self.lr             = float(data.get("lr", cosine_lr(self.step) * self.lr_scale))
                self.ema_grad_norm  = float(data.get("ema_grad_norm", 0.0))
                self.clip_rate      = float(data.get("clip_rate", 0.0))
                self.loss_history   = deque(data.get("loss_history", []), maxlen=250)
                self.snapshots      = deque(data.get("snapshots", []), maxlen=30)
                self.last_saved_at  = target.stat().st_mtime
                self.last_saved_step = self.step
            return True
        except Exception:
            return False

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def set_lr_scale(self, scale: float) -> None:
        with self.lock:
            self.lr_scale = max(0.1, min(4.0, float(scale)))
            self.lr = cosine_lr(self.step) * self.lr_scale
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.lr

    def set_lr_manual(self, new_lr: float) -> None:
        with self.lock:
            base = max(cosine_lr(self.step), 1e-6)
            clamped = max(1e-5, min(1e-2, float(new_lr)))
            self.lr_scale = max(0.1, min(4.0, clamped / base))
            self.lr = clamped
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.lr

    def reset_model(self) -> None:
        with self.lock:
            self._reset_gen    += 1
            self.model          = InternetNetV2()
            self.ema            = EMAWeights(self.model, decay=0.996)
            self.lr_scale       = 1.0
            self.lr             = cosine_lr(0)
            self.optimizer      = self._make_optimizer(self.model, self.lr)
            self.step           = 0
            self.telemetry_seq  += 1
            self.tokens_seen    = 0
            self.ema_loss       = None
            self.initial_loss   = None
            self.ema_acc        = 0.0
            self.val_loss       = None
            self.best_val_loss  = None
            self.val_metrics    = None
            self.last_step_ms   = 0.0
            self.ema_tok_s      = 0.0
            self.last_raw_grad_norm = 0.0
            self.ema_grad_norm  = 0.0
            self.clip_rate      = 0.0
            self.last_z_loss    = 0.0
            self.last_max_logit = 0.0
            self._cached_pca    = None
            self._pca_step      = -999
            self.loss_history.clear()
            self.snapshots.clear()
            self.latest_generation = ""
            self.latest_telemetry  = None
            for p in (self.checkpoint_path, self.best_checkpoint_path):
                if p and p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

    def trigger_single_step(self) -> None:
        self._step_evt.set()

    def _speed_delay(self) -> float:
        return {"step": 0.45, "slow": 0.08, "live": 0.015, "turbo": 0.0}.get(self.speed_mode, 0.015)

    def _phase_pause(self, single: bool) -> float:
        if single:
            return 0.22
        if self.speed_mode == "step":
            return 0.20
        if self.speed_mode == "slow":
            return 0.075
        return 0.0

    def _trigger_eval_async(self) -> None:
        if self._val_inflight:
            return
        with self.lock:
            ema_snap = {n: t.clone() for n, t in self.ema.shadow.items()}
            gen = self._reset_gen
        self._val_inflight = True

        def _worker() -> None:
            try:
                with self._eval_lock:
                    for n, p in self._eval_model.named_parameters():
                        if n in ema_snap:
                            p.data.copy_(ema_snap[n])
                    res = self.corpus.compute_val_metrics(self._eval_model, self.ctx_len)
                    bench_res = (
                        self.benchmark.evaluate_char_model(
                            self._eval_model, encode, self.ctx_len, step=self.step
                        )
                        if self.benchmark is not None
                        else None
                    )
                if self._reset_gen == gen:
                    if bench_res is not None:
                        self.fixed_benchmark = bench_res
                        self.regression_alert = bench_res.get("regression", self.regression_alert)
                        doms = bench_res.get("domains") or []
                        if doms:
                            self.corpus.set_domain_boosts(doms)
                            if hasattr(self.crawler, "set_domain_boosts"):
                                self.crawler.set_domain_boosts(doms)
                        if self.regression_alert.get("active") and self.regression_alert.get("severity") == "critical":
                            self.set_lr_scale(max(0.4, round(self.lr_scale * 0.85, 2)))
                    if res is not None:
                        self.val_metrics = res
                        self.val_loss = res["val_loss"]
                        # Only update best checkpoint when NOT regressing on the fixed benchmark
                        is_reg = bool(self.regression_alert.get("active"))
                        if not is_reg and (self.best_val_loss is None or res["val_loss"] < self.best_val_loss):
                            self.best_val_loss = res["val_loss"]
                            if self.best_checkpoint_path:
                                try:
                                    self.save_checkpoint(self.best_checkpoint_path, mark_saved=False)
                                except Exception:
                                    pass
            finally:
                self._val_inflight = False

        threading.Thread(target=_worker, daemon=True).start()

    def _loop(self) -> None:
        last_tel_time = 0.0
        last_val_step = 0
        last_ckpt_step = self.step
        while not self._stop_evt.is_set():
            single = self._step_evt.is_set()
            if not self.running and not single:
                time.sleep(0.05)
                continue
            if single:
                self._step_evt.clear()

            now     = time.perf_counter()
            if single or self.speed_mode in ("step", "slow"):
                capture = True
            elif self.speed_mode == "turbo":
                capture = (now - last_tel_time) >= 4.0
            else:
                capture = (now - last_tel_time) >= 1.5
            phase_delay = self._phase_pause(single) if capture else 0.0
            tel     = self.train_one_step(capture_telemetry=capture, phase_delay=phase_delay)

            if tel is not None:
                self.latest_telemetry = tel
                if capture:
                    last_tel_time = now
                if self.step >= 15 and (self.val_loss is None or self.fixed_benchmark is None or self.step - last_val_step >= 25):
                    self._trigger_eval_async()
                    last_val_step = self.step
                if self.checkpoint_path and (
                    (self.step >= 25 and not self.checkpoint_path.exists())
                    or self.step - last_ckpt_step >= 100
                ):
                    try:
                        self.save_checkpoint()
                    except Exception:
                        pass
                    last_ckpt_step = self.step
            elif not capture:
                pass
            else:
                time.sleep(0.18)
                continue

            d = self._speed_delay()
            if d > 0 and not single:
                time.sleep(d)

    def _layer_targets(self) -> list[tuple[str, nn.Parameter]]:
        targets: list[tuple[str, nn.Parameter]] = [("Tok Emb", self.model.tok_emb.weight)]
        for bi, blk_obj in enumerate(self.model.blocks, start=1):
            targets.append((f"Attn {bi}", blk_obj.attn.proj.weight))
            targets.append((f"SwiGLU {bi}", blk_obj.mlp.proj.weight))
        return targets

    def _emit_phase(self, tel: dict) -> dict:
        self.telemetry_seq += 1
        tel["seq"] = self.telemetry_seq
        self.latest_telemetry = tel
        return tel

    def train_one_step(self, capture_telemetry: bool = True, phase_delay: float = 0.0) -> dict | None:
        sample = self.corpus.sample_batch(self.batch_size, self.ctx_len)
        if sample is None:
            return None

        x, y, doc = sample
        gen = self._reset_gen
        emit_phases = capture_telemetry and phase_delay > 0.0

        # ── Phase 1: Forward Pass ────────────────────────────────────────────
        with self.lock:
            if self._reset_gen != gen:
                return None
            tf0 = time.perf_counter()
            self.model.train()
            logits, taps = self.model(x, capture=capture_telemetry)
            fwd_ms = (time.perf_counter() - tf0) * 1000.0
            phase_ms = {"forward": round(fwd_ms, 2), "loss": 0.0, "backward": 0.0, "update": 0.0}
            if emit_phases:
                layer_stats = self._collect_layer_stats(taps=taps, deltas=None, zero_grads=True)
                self._emit_phase(self._build_telemetry(
                    x, y, logits, taps, layer_stats, doc,
                    loss_val=None, acc_val=None, phase="forward", phase_ms=dict(phase_ms),
                ))
        if emit_phases:
            time.sleep(phase_delay)

        # ── Phase 2: Cross-Entropy + Z-Loss Regularization ───────────────────
        with self.lock:
            if self._reset_gen != gen or self._stop_evt.is_set():
                return None
            tl0 = time.perf_counter()
            ce_loss = F.cross_entropy(logits.view(-1, self.model.vocab_size), y.view(-1))
            z_loss = 1e-4 * (torch.logsumexp(logits.float(), dim=-1) ** 2).mean()
            loss = ce_loss + z_loss
            loss_val = float(ce_loss.item())
            doc.last_loss = loss_val if doc.last_loss is None else (0.7 * doc.last_loss + 0.3 * loss_val)
            self.last_z_loss = float(z_loss.item())
            self.last_max_logit = float(logits.detach().abs().max().item())
            acc_val  = float((logits.argmax(-1) == y).float().mean().item())
            loss_ms  = (time.perf_counter() - tl0) * 1000.0
            phase_ms["loss"] = round(loss_ms, 2)
            if emit_phases:
                layer_stats = self._collect_layer_stats(taps=taps, deltas=None, zero_grads=True)
                self._emit_phase(self._build_telemetry(
                    x, y, logits, taps, layer_stats, doc,
                    loss_val=loss_val, acc_val=acc_val, phase="loss", phase_ms=dict(phase_ms),
                ))
        if emit_phases:
            time.sleep(phase_delay * 0.85)

        # ── Phase 3: Backward Pass (Autograd Gradients) ──────────────────────
        with self.lock:
            if self._reset_gen != gen or self._stop_evt.is_set():
                return None
            tb0 = time.perf_counter()
            loss.backward()
            bwd_ms = (time.perf_counter() - tb0) * 1000.0
            phase_ms["backward"] = round(bwd_ms, 2)
            layer_stats = self._collect_layer_stats(taps=taps, deltas=None) if capture_telemetry else []
            if emit_phases:
                self._emit_phase(self._build_telemetry(
                    x, y, logits, taps, layer_stats, doc,
                    loss_val=loss_val, acc_val=acc_val, phase="backward", phase_ms=dict(phase_ms),
                ))
        if emit_phases:
            time.sleep(phase_delay)

        # ── Phase 4: Global Grad Clip + Decoupled AdamW + EMA ────────────────
        with self.lock:
            if self._reset_gen != gen or self._stop_evt.is_set():
                return None
            tu0 = time.perf_counter()
            targets = self._layer_targets()
            prev_w = [p.detach().clone() for _, p in targets] if capture_telemetry else None

            raw_gn = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip).item())
            self.last_raw_grad_norm = raw_gn
            self.ema_grad_norm = raw_gn if self.ema_grad_norm == 0.0 else 0.90 * self.ema_grad_norm + 0.10 * raw_gn
            self.clip_rate = 0.95 * self.clip_rate + 0.05 * (1.0 if raw_gn > self.grad_clip else 0.0)

            self.lr = cosine_lr(self.step) * self.lr_scale
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.lr
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.ema.update(self.model)
            upd_ms = (time.perf_counter() - tu0) * 1000.0
            phase_ms["update"] = round(upd_ms, 2)

            if capture_telemetry and prev_w is not None:
                deltas = [float((p.detach() - pw).norm()) for (_, p), pw in zip(targets, prev_w)]
                for st, (_, p), dn in zip(layer_stats, targets, deltas):
                    wn = max(float(p.detach().norm()), 1e-8)
                    st["weight_norm"]  = round(wn, 3)
                    st["delta_norm"]   = round(dn, 6)
                    st["update_ratio"] = round(dn / wn, 7)

            self.step        += 1
            n_tok = int(x.numel())
            self.tokens_seen += n_tok
            self.ema_loss     = loss_val if self.ema_loss is None else 0.93 * self.ema_loss + 0.07 * loss_val
            if self.initial_loss is None:
                self.initial_loss = loss_val
            self.ema_acc = acc_val if self.step == 1 else 0.93 * self.ema_acc + 0.07 * acc_val
            step_ms = fwd_ms + loss_ms + bwd_ms + upd_ms
            self.last_step_ms = round(step_ms, 2)
            inst_tok_s = n_tok / max(step_ms / 1000.0, 1e-4)
            self.ema_tok_s = inst_tok_s if self.ema_tok_s == 0.0 else 0.85 * self.ema_tok_s + 0.15 * inst_tok_s

            if self.step == 1 or self.step % 10 == 0 or (
                capture_telemetry and (not self.loss_history or self.step - self.loss_history[-1]["step"] >= 5)
            ):
                self.loss_history.append({
                    "step":      self.step,
                    "loss":      round(loss_val, 4),
                    "ema_loss":  round(self.ema_loss, 4),
                    "val_loss":  self.val_loss,
                    "bpc":       round(self.ema_loss / math.log(2), 3),
                    "acc":       round(self.ema_acc * 100.0, 2),
                    "grad_norm": round(raw_gn, 3),
                    "lr":        round(self.lr, 6),
                })

            if self.step in (1, 25, 100, 250, 500) or self.step % 500 == 0:
                seed_text = doc.text[:28].strip() or self.active_prompt
                ema_snap = {n: t.clone() for n, t in self.ema.shadow.items()}
                snap_step = self.step
                snap_loss = round(self.ema_loss, 3)
                snap_title = doc.title[:52]
                snap_source = doc.source

                def _run_milestone_gen() -> None:
                    with self._eval_lock:
                        for n, p in self._eval_model.named_parameters():
                            if n in ema_snap:
                                p.data.copy_(ema_snap[n])
                        self._eval_model.eval()
                        out = self._eval_model.generate(
                            seed_text, max_new_tokens=110,
                            temperature=0.82, top_p=0.92, rep_penalty=1.18,
                        )
                    assert isinstance(out, str)
                    self.latest_generation = out
                    self.snapshots.appendleft({
                        "step":   snap_step,
                        "loss":   snap_loss,
                        "topic":  snap_title,
                        "source": snap_source,
                        "prompt": seed_text[:40],
                        "output": out,
                    })

                threading.Thread(target=_run_milestone_gen, daemon=True).start()

            if not capture_telemetry:
                if self.latest_telemetry is not None:
                    self.telemetry_seq += 1
                    self.latest_telemetry["seq"] = self.telemetry_seq
                    self.latest_telemetry["step"] = self.step
                    self.latest_telemetry["tokens_seen"] = self.tokens_seen
                    self.latest_telemetry["loss"] = round(self.ema_loss, 4)
                    self.latest_telemetry["ema_loss"] = round(self.ema_loss, 4)
                    self.latest_telemetry["bpc"] = round(self.ema_loss / math.log(2), 3)
                    self.latest_telemetry["perplexity"] = round(math.exp(min(self.ema_loss, 10.0)), 2)
                    self.latest_telemetry["ema_acc"] = round(self.ema_acc * 100.0, 1)
                    self.latest_telemetry["lr"] = round(self.lr, 7)
                    self.latest_telemetry["step_ms"] = round(step_ms, 2)
                    self.latest_telemetry["tok_per_sec"] = round(self.ema_tok_s, 0)
                    self.latest_telemetry["loss_history"] = list(self.loss_history)
                return None

            final_phase = "update" if emit_phases else "live"
            return self._emit_phase(self._build_telemetry(
                x, y, logits, taps, layer_stats, doc,
                loss_val=loss_val, acc_val=acc_val, phase=final_phase, phase_ms=phase_ms,
            ))

    def _collect_layer_stats(
        self,
        taps: dict | None = None,
        deltas: list[float] | None = None,
        zero_grads: bool = False,
    ) -> list[dict]:
        stats: list[dict] = []
        tap_keys = ["emb"]
        for bi in range(1, self.model.L + 1):
            tap_keys.extend([f"attn{bi}", f"mlp{bi}"])

        for idx, (name, p) in enumerate(self._layer_targets()):
            wn = float(p.detach().norm())
            gn = 0.0 if zero_grads or p.grad is None else float(p.grad.detach().norm())
            dn = deltas[idx] if deltas is not None else 0.0

            # Real AdamW optimizer state moments (exp_avg_sq second moment RMS)
            opt_st = self.optimizer.state.get(p)
            v_rms = 0.0
            m_rms = 0.0
            if opt_st and "exp_avg_sq" in opt_st:
                v_rms = float(opt_st["exp_avg_sq"].detach().clamp_min(0.0).sqrt().mean().item())
            if opt_st and "exp_avg" in opt_st:
                m_rms = float(opt_st["exp_avg"].detach().abs().mean().item())

            # Real activation RMS & zero-band sparsity on corresponding residual tap
            act_sparsity = 0.0
            act_max = 0.0
            if taps is not None and idx < len(tap_keys):
                t = taps.get(tap_keys[idx])
                if t is not None:
                    v = t[0, -1, :].detach()
                    act_sparsity = round(float((v.abs() < 0.05).float().mean().item()) * 100.0, 1)
                    act_max = round(float(v.abs().max().item()), 2)

            stats.append({
                "name":         name,
                "shape":        list(p.shape),
                "weight_norm":  round(wn, 3),
                "grad_norm":    round(gn, 4),
                "delta_norm":   round(dn, 6),
                "update_ratio": round(dn / max(wn, 1e-8), 7) if deltas is not None else round((self.lr * gn) / max(wn, 1e-8), 7),
                "adam_v_rms":   round(v_rms, 6),
                "adam_m_rms":   round(m_rms, 6),
                "sparsity_pct": act_sparsity,
                "act_max":      act_max,
            })
        return stats

    def _extract_edges(self, w: torch.Tensor, in_idx: list[int], out_idx: list[int]) -> list[list[float]]:
        with torch.no_grad():
            sub = w[out_idx][:, in_idx]
            return [[round(float(v), 4) for v in row] for row in sub]

    def _extract_ov_edges(self, blk_obj: TransformerBlockV2) -> list[list[float]]:
        """Exact Attention Value-Output circuit submatrix W_O @ W_V on VIS_INDICES."""
        D = self.model.D
        with torch.no_grad():
            wv = blk_obj.attn.qkv.weight[2 * D : 3 * D]
            ov = blk_obj.attn.proj.weight @ wv
            return self._extract_edges(ov, VIS_INDICES, VIS_INDICES)

    def _extract_swiglu_edges(self, blk_obj: TransformerBlockV2) -> list[list[float]]:
        """Exact input-dependent SwiGLU Jacobian (W_proj * silu_gate) @ W_val on VIS_INDICES."""
        with torch.no_grad():
            if blk_obj.mlp.last_gate is not None:
                eff_proj = blk_obj.mlp.proj.weight * blk_obj.mlp.last_gate.unsqueeze(0)
            else:
                eff_proj = blk_obj.mlp.proj.weight
            mat = eff_proj @ blk_obj.mlp.value.weight
            return self._extract_edges(mat, VIS_INDICES, VIS_INDICES)

    def _build_telemetry(
        self,
        x: torch.Tensor, y: torch.Tensor,
        logits: torch.Tensor, taps: dict,
        layer_stats: list[dict],
        doc: WebDocument,
        loss_val: float | None, acc_val: float | None,
        phase: str = "live",
        phase_ms: dict[str, float] | None = None,
    ) -> dict:
        ctx_ids     = [int(i) for i in x[0].tolist()]
        target_id   = int(y[0, -1].item())
        ctx_display = "".join(ITOS.get(i, "") for i in ctx_ids)
        cur_loss    = loss_val if loss_val is not None else (self.ema_loss or 4.585)
        cur_acc     = acc_val if acc_val is not None else self.ema_acc

        with torch.no_grad():
            probs             = F.softmax(logits[0, -1], dim=-1)
            top_vals, top_ids = torch.topk(probs, 10)
            top_preds = [
                {
                    "id":        int(tid), "char": display_char(int(tid)),
                    "prob":      round(float(pv), 4),
                    "logit":     round(float(logits[0, -1, int(tid)].item()), 3),
                    "is_target": int(tid) == target_id,
                }
                for pv, tid in zip(top_vals, top_ids)
            ]

            tail_ids   = ctx_ids[-8:]
            input_emb  = [
                [round(float(v), 4) for v in self.model.tok_emb.weight[tid, VIS_INDICES]]
                for tid in tail_ids
            ]
            blk0_att = self.model.blocks[0].attn.last_attn
            if blk0_att is not None:
                att_tail = blk0_att[:, -1, -len(tail_ids):].mean(dim=0)
                input_attn = [round(float(v), 4) for v in att_tail]
            else:
                input_attn = [round(1.0 / max(1, len(tail_ids)), 4)] * len(tail_ids)

            logit_lens = self.model.compute_logit_lens(taps, target_id)
            if self._cached_pca is None or self.step - self._pca_step >= 20:
                self._cached_pca = self.model.compute_embedding_pca()
                self._pca_step = self.step

        # Neuron activations, gradients & full-width layer RMS for all taps
        node_keys = ["emb"]
        for bi in range(1, self.model.L + 1):
            node_keys.extend([f"attn{bi}", f"mlp{bi}"])
        nodes: dict[str, dict] = {}
        for k in node_keys:
            if k not in taps:
                continue
            t = taps[k]
            seq_idx = t.shape[1] - 1
            vec = t[0, seq_idx]
            rms_val = float(vec.detach().pow(2).mean().sqrt().item())
            acts = [round(float(vec[i].item()), 4) for i in VIS_INDICES]
            grads = [
                round(float(t.grad[0, seq_idx, i].item()), 5)
                if (t.grad is not None and phase in ("backward", "update", "live")) else 0.0
                for i in VIS_INDICES
            ]
            nodes[k] = {"acts": acts, "grads": grads, "rms": round(rms_val, 4)}

        # Real effective PyTorch matrices across every consecutive stage
        edges: dict[str, list] = {"input_emb": input_emb}
        prev_tap = "emb"
        for bi, blk_obj in enumerate(self.model.blocks, start=1):
            attn_k = f"attn{bi}"
            mlp_k  = f"mlp{bi}"
            edges[f"{prev_tap}_{attn_k}"] = self._extract_ov_edges(blk_obj)
            edges[f"{attn_k}_{mlp_k}"]    = self._extract_swiglu_edges(blk_obj)
            prev_tap = mlp_k
        edges[f"{prev_tap}_out"] = self._extract_edges(
            self.model.head.weight, VIS_INDICES, [p["id"] for p in top_preds[:8]]
        )

        # Attention heatmaps, entropy (bits), and mean lookback span across all blocks
        tail = min(20, len(ctx_ids))
        attn_payload: dict[str, object] = {}
        attn_entropy: dict[str, float] = {}
        head_metrics: dict[str, list[dict]] = {}
        with torch.no_grad():
            for bi, blk_obj in enumerate(self.model.blocks):
                att = blk_obj.attn.last_attn
                if att is not None:
                    key = f"block{bi+1}"
                    attn_payload[key] = [
                        [[round(float(v), 3) for v in row] for row in head[-tail:, -tail:]]
                        for head in att
                    ]
                    last_row = att[:, -1, :].clamp_min(1e-9)
                    ent_per_head = -(last_row * torch.log2(last_row)).sum(dim=-1)
                    attn_entropy[key] = round(float(ent_per_head.mean().item()), 2)
                    # Exact causal lookback span: E[T-1 - j] from final query position
                    T_att = att.shape[-1]
                    dists = torch.arange(T_att - 1, -1, -1, dtype=att.dtype, device=att.device)
                    spans = (last_row * dists).sum(dim=-1)
                    prev_tok_w = last_row[:, -2] if T_att >= 2 else last_row[:, -1]
                    hm_list: list[dict] = []
                    for hd in range(att.shape[0]):
                        sp = float(spans[hd].item())
                        eb = float(ent_per_head[hd].item())
                        ptw = float(prev_tok_w[hd].item())
                        role = "prev-tok" if ptw > 0.32 else ("local" if sp < 7.0 else "broad")
                        hm_list.append({
                            "head": hd + 1,
                            "entropy": round(eb, 2),
                            "span": round(sp, 1),
                            "role": role,
                        })
                    head_metrics[key] = hm_list
        if attn_payload:
            attn_payload["chars"] = [display_char(i) for i in ctx_ids[-tail:]]
            attn_payload["entropy"] = attn_entropy
            attn_payload["head_metrics"] = head_metrics

        cr = self.crawler
        crawl_dict = {
            "auto_crawl":       getattr(cr, "auto_crawl", True),
            "source_mode":      getattr(cr, "source_mode", "curated"),
            "status":           getattr(cr, "current_status", ""),
            "total_pages":      self.corpus.total_pages_crawled,
            "total_chars":      self.corpus.total_chars_crawled,
            "rejected_quality": self.corpus.rejected_quality,
            "rejected_dup":     self.corpus.rejected_dup,
            "active_docs":      len(self.corpus.docs),
            "queue_size":       (
                sum(len(getattr(cr, a, [])) for a in ("priority_targets", "discovered_urls"))
                + len(getattr(getattr(cr, "robots", None), "frontier", []))
            ),
            "docs":             self.corpus.snapshot_docs(20),
            "events":           list(getattr(cr, "events", []))[:18],
            "source_counts":    getattr(cr, "source_counts", {}),
            "enabled_sources":  sorted(getattr(cr, "enabled_sources", [])),
            "source_health":    getattr(cr, "source_health", {}),
            "robots_stats":     cr.robots_stats() if hasattr(cr, "robots_stats") else {},
        }

        ema_display = self.ema_loss if self.ema_loss is not None else cur_loss
        return {
            "type":          "telemetry",
            "version":       4,
            "seq":           self.telemetry_seq,
            "num_blocks":    self.model.L,
            "vis_stride":    VIS_STRIDE,
            "node_order":    node_keys,
            "phase":         phase,
            "phase_ms":      phase_ms or {"forward": 0.0, "loss": 0.0, "backward": 0.0, "update": 0.0},
            "running":       self.running,
            "speed_mode":    self.speed_mode,
            "lr":            round(self.lr, 7),
            "lr_scale":      round(self.lr_scale, 2),
            "step":          self.step,
            "tokens_seen":   self.tokens_seen,
            "step_ms":       round(self.last_step_ms, 2),
            "tok_per_sec":   round(self.ema_tok_s, 0),
            "loss":          round(cur_loss, 4),
            "ema_loss":      round(ema_display, 4),
            "bpc":           round(ema_display / math.log(2), 3),
            "val_loss":      self.val_loss,
            "best_val_loss": self.best_val_loss,
            "val_metrics":   self.val_metrics,
            "fixed_benchmark":  self.fixed_benchmark,
            "regression_alert": self.regression_alert,
            "domain_boosts":    dict(self.corpus._domain_boosts),
            "initial_loss":  round(self.initial_loss or cur_loss, 4),
            "perplexity":    round(math.exp(min(ema_display, 10.0)), 2),
            "acc":           round(cur_acc * 100.0, 1),
            "ema_acc":       round(self.ema_acc * 100.0, 1),
            "grad_norm_raw": round(self.last_raw_grad_norm, 3),
            "ema_grad_norm": round(self.ema_grad_norm, 3),
            "clip_rate":     round(self.clip_rate * 100.0, 1),
            "z_loss":        round(self.last_z_loss, 5),
            "max_logit":     round(self.last_max_logit, 2),
            "param_count":   sum(p.numel() for p in self.model.parameters()),
            "arch":          f"{self.model.D}d · {self.model.H}h · {self.model.L}L · ctx{self.model.CTX}",
            "context_window": ctx_display,
            "input_tail":    [display_char(i) for i in tail_ids],
            "input_attn":    input_attn,
            "target_char":   display_char(target_id),
            "target_prob":   round(float(probs[target_id].item()), 4),
            "top_preds":     top_preds,
            "nodes":         nodes,
            "edges":         edges,
            "layer_stats":   layer_stats,
            "attention":     attn_payload,
            "logit_lens":    logit_lens,
            "embedding_pca": {
                **(self._cached_pca or {}),
                "ctx_ids": tail_ids,
                "pred_ids": [p["id"] for p in top_preds[:5]],
            },
            "checkpoint": {
                "last_saved_at":   self.last_saved_at,
                "last_saved_step": self.last_saved_step,
                "best_val_loss":   self.best_val_loss,
                "has_best":        bool(self.best_checkpoint_path and self.best_checkpoint_path.exists()),
            },
            "loss_history":  list(self.loss_history),
            "active_doc":    doc.summary(),
            "crawler":       crawl_dict,
            "snapshots":     list(self.snapshots)[:15],
        }

    def inspect_prompt(
        self,
        prompt: str,
        max_new_tokens: int = 140,
        temperature: float = 0.82,
        top_p: float = 0.92,
        top_k: int = 50,
        rep_penalty: float = 1.18,
        greedy: bool = False,
    ) -> dict:
        self.active_prompt = prompt
        cleaned = clean_text(prompt) or " "
        with self.lock:
            ema_snap = {n: t.clone() for n, t in self.ema.shadow.items()}
            cur_step = self.step
            cur_val  = self.val_loss

        with self._eval_lock:
            for n, p in self._eval_model.named_parameters():
                if n in ema_snap:
                    p.data.copy_(ema_snap[n])
            self._eval_model.eval()
            ids = encode(cleaned)[-self.ctx_len:]
            x   = torch.tensor([ids], dtype=torch.long)
            with torch.no_grad():
                logits, _ = self._eval_model(x, capture=False)
                probs     = F.softmax(logits[0, -1], dim=-1)
                top_vals, top_ids = torch.topk(probs, 10)
                top_next  = [
                    {"char": display_char(int(t)), "prob": round(float(p), 4)}
                    for p, t in zip(top_vals, top_ids)
                ]
            completion, trace = self._eval_model.generate(
                cleaned, max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p,
                top_k=top_k, rep_penalty=rep_penalty,
                greedy=greedy, return_trace=True,
            )

        mean_prob = round(sum(t["prob"] for t in trace) / max(1, len(trace)) * 100.0, 1)
        mean_ent  = round(sum(t["entropy"] for t in trace) / max(1, len(trace)), 2)
        self.latest_generation = completion
        return {
            "prompt":       prompt,
            "completion":   completion,
            "top_next":     top_next,
            "trace":        trace,
            "mean_prob":    mean_prob,
            "mean_entropy": mean_ent,
            "step":         cur_step,
            "val_loss":     cur_val,
        }
