"""
bpe_experiment.py — Experimental Byte-Level BPE Transformer & Fair Char-vs-BPE Comparison.

Reuses the exact same TransformerBlockV2 architecture (Pre-RMSNorm, SwiGLU, RoPE)
with a 2,048-token Byte-Level BPE tokenizer trained on non-benchmark archive text,
parameter-matched (~1.08M params) against the 98-char InternetNetV2 (~1.12M params).

Fair Comparison Metric:
  Cross-entropy per token cannot be compared across different vocabulary sizes because
  one BPE token encodes ~3.5-4.2 characters. Instead, both models are evaluated on
  the exact same locked FixedBenchmarkSuite using invariant Bits-Per-Byte (BPB):
      BPB = (sum_token_NLL_nats / ln(2)) / total_utf8_bytes
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import threading
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from tokenizers.trainers import BpeTrainer

from benchmark_eval import DOMAINS, FixedBenchmarkSuite
from brain_v2 import RMSNorm, TransformerBlockV2, encode as char_encode


class ExperimentalBPENet(nn.Module):
    """Parameter-matched (~1.08M) experimental Transformer using a learned Byte-Level BPE vocab."""

    D = 96
    H = 4
    L = 8
    CTX = 256

    def __init__(self, vocab_size: int = 2048) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.ctx_len = self.CTX
        self.tok_emb = nn.Embedding(self.vocab_size, self.D)
        self.blocks = nn.ModuleList([
            TransformerBlockV2(self.D, self.H, self.CTX) for _ in range(self.L)
        ])
        self.norm_f = RMSNorm(self.D)
        self.head = nn.Linear(self.D, self.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying keeps param budget ~1.08M

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x, _, _ = blk(x, capture=False)
        return self.head(self.norm_f(x))

    @torch.no_grad()
    def generate(
        self,
        tokenizer: Tokenizer,
        prompt: str,
        max_new_tokens: int = 36,
        temperature: float = 0.75,
        top_p: float = 0.9,
    ) -> str:
        was_t = self.training
        self.eval()
        ids = tokenizer.encode(prompt).ids
        if not ids:
            ids = [2]  # <bos>
        ctx = torch.tensor(ids[-self.CTX:], dtype=torch.long).unsqueeze(0)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            logits = self(ctx[:, -self.CTX:])[0, -1]
            logits = logits / max(0.05, temperature)
            probs = F.softmax(logits, dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_p, dim=-1)
            mask = (cum - sorted_p) > top_p
            sorted_p[mask] = 0.0
            sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-8)
            next_id = int(sorted_idx[torch.multinomial(sorted_p, 1)].item())
            generated.append(next_id)
            ctx = torch.cat([ctx, torch.tensor([[next_id]], dtype=torch.long)], dim=1)
        if was_t:
            self.train()
        return tokenizer.decode(generated)


class BPEExperimentEngine:
    """Manages BPE tokenizer training, experimental model training, and fair benchmark comparisons."""

    def __init__(
        self,
        archive,
        benchmark: FixedBenchmarkSuite,
        tok_path: Path,
        ckpt_path: Path,
        vocab_size: int = 2048,
    ) -> None:
        self.archive = archive
        self.benchmark = benchmark
        self.tok_path = tok_path
        self.ckpt_path = ckpt_path
        self.vocab_size = int(vocab_size)

        self._lock = threading.Lock()
        self.status = "idle"  # idle | running | ready | error
        self.error = ""
        self.tokenizer: Tokenizer | None = None
        self.model: ExperimentalBPENet | None = None
        self.optimizer: torch.optim.AdamW | None = None
        self.step = 0
        self.tokens_seen = 0
        self.bytes_seen = 0
        self.ema_loss: float | None = None
        self.last_comparison: dict | None = None
        self.auto_train: bool = False
        self._stop_evt = threading.Event()
        self._bg_thread: threading.Thread | None = None

        self._load_existing()

    def set_auto_train(self, enabled: bool) -> dict:
        self.auto_train = bool(enabled)
        return self.state_summary()

    def start_background_loop(self, char_trainer) -> None:
        if self._bg_thread is not None and self._bg_thread.is_alive():
            return
        self._stop_evt.clear()

        def _worker() -> None:
            while not self._stop_evt.is_set():
                if self.auto_train and self.status != "running":
                    self.run_comparison_sync(char_trainer, train_steps=12)
                for _ in range(18):
                    if self._stop_evt.is_set():
                        return
                    time.sleep(1.0)

        self._bg_thread = threading.Thread(target=_worker, daemon=True)
        self._bg_thread.start()

    def stop(self) -> None:
        self._stop_evt.set()

    def _load_existing(self) -> None:
        if self.tok_path.exists():
            try:
                self.tokenizer = Tokenizer.from_file(str(self.tok_path))
                self.vocab_size = self.tokenizer.get_vocab_size()
            except Exception:
                self.tokenizer = None
        if self.tokenizer is not None and self.ckpt_path.exists():
            try:
                data = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
                vs = int(data.get("vocab_size", self.vocab_size))
                m = ExperimentalBPENet(vocab_size=vs)
                m.load_state_dict(data["model"])
                opt = torch.optim.AdamW(m.parameters(), lr=1.8e-3, betas=(0.9, 0.95), weight_decay=0.04)
                if "optimizer" in data:
                    try:
                        opt.load_state_dict(data["optimizer"])
                    except Exception:
                        pass
                self.model = m
                self.optimizer = opt
                self.step = int(data.get("step", 0))
                self.tokens_seen = int(data.get("tokens_seen", 0))
                self.bytes_seen = int(data.get("bytes_seen", 0))
                self.ema_loss = data.get("ema_loss")
                self.last_comparison = data.get("last_comparison")
                self.status = "ready"
            except Exception:
                pass

    def _save(self) -> None:
        if self.model is None:
            return
        self.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocab_size": self.vocab_size,
            "model": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
            "optimizer": self.optimizer.state_dict() if self.optimizer else None,
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "bytes_seen": self.bytes_seen,
            "ema_loss": self.ema_loss,
            "last_comparison": self.last_comparison,
        }
        tmp = self.ckpt_path.with_suffix(".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, self.ckpt_path)

    def train_tokenizer(self, max_docs: int = 240) -> Tokenizer:
        """Train Byte-Level BPE tokenizer (with FIM specials) strictly on non-benchmark archive text."""
        import hashlib
        bench_hashes, bench_urls = self.benchmark.exclusion_sets()
        rows: list[dict] = []
        for src in ("github", "stackexchange", "local", "arxiv", None):
            rows.extend(self.archive.sample_training_texts(limit=max(24, max_docs // 5), source=src))
        seen_ids: set[str] = set()
        texts: list[str] = []
        for r in rows:
            u = r.get("url", "")
            if u in bench_urls or u in seen_ids:
                continue
            seen_ids.add(u)
            txt = (r.get("text") or "").strip()
            if len(txt) >= 120:
                h = hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest()[:24]
                if h not in bench_hashes:
                    texts.append(txt[:8000])
        if not texts:
            texts = [
                "def forward(self, x):\n    return self.proj(x)\n"
                "Transformers use multi-head self-attention and rotary position embeddings to process text. "
                "Neural networks optimize cross-entropy loss with gradient descent and weight decay.\n"
            ] * 8

        tok = Tokenizer(BPE(unk_token="<unk>"))
        tok.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
        tok.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            min_frequency=2,
            special_tokens=[
                "<pad>", "<unk>", "<bos>",
                "<fim_prefix>", "<fim_middle>", "<fim_suffix>", "<code/>",
            ],
        )
        tok.train_from_iterator(texts, trainer=trainer)
        self.tok_path.parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(self.tok_path))
        return tok

    def _fim_special_ids(self) -> tuple[int, int, int] | None:
        if self.tokenizer is None:
            return None
        fp = self.tokenizer.token_to_id("<fim_prefix>")
        fm = self.tokenizer.token_to_id("<fim_middle>")
        fs = self.tokenizer.token_to_id("<fim_suffix>")
        if fp is None or fm is None or fs is None:
            return None
        return int(fp), int(fm), int(fs)

    def complete_code(self, prefix: str, suffix: str = "", max_new_tokens: int = 48) -> str:
        """Complete code left-to-right or Fill-in-the-Middle using ExperimentalBPENet."""
        with self._lock:
            self.ensure_initialized()
            assert self.tokenizer is not None and self.model is not None
            fim = self._fim_special_ids()
            if suffix.strip() and fim is not None:
                fp, fm, fs = fim
                p_ids = self.tokenizer.encode(prefix).ids[-140:]
                s_ids = self.tokenizer.encode(suffix).ids[:80]
                ids = [fp] + p_ids + [fs] + s_ids + [fm]
                ctx = torch.tensor(ids[-self.model.CTX:], dtype=torch.long).unsqueeze(0)
                was_t = self.model.training
                self.model.eval()
                generated: list[int] = []
                with torch.no_grad():
                    for _ in range(max_new_tokens):
                        logits = self.model(ctx[:, -self.model.CTX:])[0, -1]
                        probs = F.softmax(logits / 0.35, dim=-1)
                        next_id = int(torch.multinomial(probs, 1).item())
                        if next_id in (0, 2, fp, fm, fs):
                            break
                        generated.append(next_id)
                        ctx = torch.cat([ctx, torch.tensor([[next_id]], dtype=torch.long)], dim=1)
                if was_t:
                    self.model.train()
                return self.tokenizer.decode(generated)
            return self.model.generate(self.tokenizer, prefix, max_new_tokens=max_new_tokens, temperature=0.35)

    def ensure_initialized(self) -> None:
        if self.tokenizer is None:
            self.tokenizer = self.train_tokenizer()
            self.vocab_size = self.tokenizer.get_vocab_size()
        if self.model is None or self.model.vocab_size != self.vocab_size:
            self.model = ExperimentalBPENet(vocab_size=self.vocab_size)
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=1.8e-3, betas=(0.9, 0.95), weight_decay=0.04
            )
            self.step = 0
            self.tokens_seen = 0
            self.bytes_seen = 0
            self.ema_loss = None

    def _eval_model_bpb_on_benchmark(self, model, is_bpe: bool) -> dict:
        """Evaluate either BPE or Char model on the exact same FixedBenchmarkSuite in Bits-Per-Byte."""
        was_t = model.training
        model.eval()
        total_nll = 0.0
        total_bytes = 0
        total_tokens = 0
        total_raw_chars = 0
        by_dom: dict[str, dict] = {d: {"nll": 0.0, "bytes": 0, "tokens": 0} for d in DOMAINS}

        with torch.no_grad():
            for it in self.benchmark.items:
                txt = it["text"]
                if is_bpe:
                    assert self.tokenizer is not None
                    enc = self.tokenizer.encode(txt)
                    ids = enc.ids
                    ctx_lim = model.ctx_len
                    ids = ids[: ctx_lim + 1]
                    if len(ids) < 16:
                        continue
                    # Reconstruct exact decoded text span evaluated so byte denominator matches 1:1
                    evaluated_txt = self.tokenizer.decode(ids[:-1])
                    eval_bytes = max(1, len(evaluated_txt.encode("utf-8", errors="ignore")))
                    eval_chars = max(1, len(evaluated_txt))
                else:
                    raw_ids = char_encode(txt)
                    ctx_lim = model.ctx_len
                    ids = raw_ids[: ctx_lim + 1]
                    if len(ids) < 32:
                        continue
                    evaluated_txt = txt[: len(ids) - 1]
                    eval_bytes = max(1, len(evaluated_txt.encode("utf-8", errors="ignore")))
                    eval_chars = max(1, len(evaluated_txt))

                t_inp = torch.tensor(ids[:-1], dtype=torch.long).unsqueeze(0)
                t_tgt = torch.tensor(ids[1:], dtype=torch.long).unsqueeze(0)
                out = model(t_inp)
                logits = out[0] if isinstance(out, tuple) else out
                lv = float(F.cross_entropy(logits.view(-1, model.vocab_size), t_tgt.view(-1)).item())
                n_toks = int(t_tgt.numel())

                total_nll += lv * n_toks
                total_tokens += n_toks
                total_bytes += eval_bytes
                total_raw_chars += eval_chars

                dom = it["domain"]
                if dom in by_dom:
                    by_dom[dom]["nll"] += lv * n_toks
                    by_dom[dom]["bytes"] += eval_bytes
                    by_dom[dom]["tokens"] += n_toks

        if was_t:
            model.train()

        bpb = (total_nll / math.log(2.0)) / max(1, total_bytes)
        tok_nll = total_nll / max(1, total_tokens)
        dom_bpb = {
            d: round((st["nll"] / math.log(2.0)) / max(1, st["bytes"]), 3)
            for d, st in by_dom.items()
            if st["bytes"] > 0
        }
        return {
            "params": sum(p.numel() for p in model.parameters()),
            "vocab_size": model.vocab_size,
            "ctx_tokens": model.ctx_len,
            "chars_per_token": round(total_raw_chars / max(1, total_tokens), 2),
            "token_loss": round(tok_nll, 4),
            "bpb": round(bpb, 3),
            "byte_ppl": round(2.0 ** min(bpb, 12.0), 2),
            "domains_bpb": dom_bpb,
            "evaluated_bytes": total_bytes,
        }

    def run_comparison_sync(self, char_trainer, train_steps: int = 35) -> dict:
        """Train BPE experimental model for N steps on archive text, then benchmark both fairly."""
        with self._lock:
            self.status = "running"
            self.error = ""
        try:
            self.ensure_initialized()
            assert self.tokenizer is not None and self.model is not None and self.optimizer is not None

            bench_hashes, bench_urls = self.benchmark.exclusion_sets()
            docs = self.archive.sample_training_texts(limit=80)
            pool_ids: list[torch.Tensor] = []
            for d in docs:
                if d.get("url") in bench_urls:
                    continue
                txt = (d.get("text") or "").strip()
                if len(txt) < 250:
                    continue
                ids = self.tokenizer.encode(txt[:10_000]).ids
                if len(ids) >= 36:
                    pool_ids.append(torch.tensor(ids, dtype=torch.long))

            if not pool_ids:
                with self._lock:
                    self.status = "error"
                    self.error = "Need archived documents to train BPE experiment."
                return self.state_summary()

            import random
            t_train0 = time.perf_counter()
            self.model.train()
            batch_sz = 4
            ctx = self.model.ctx_len
            fim_ids = self._fim_special_ids()
            for _ in range(max(1, min(120, int(train_steps)))):
                xs: list[torch.Tensor] = []
                ys: list[torch.Tensor] = []
                for _b in range(batch_sz):
                    seq = random.choice(pool_ids)
                    if len(seq) > ctx + 1:
                        s = random.randint(0, len(seq) - ctx - 1)
                        ch = seq[s : s + ctx + 1]
                    else:
                        parts = [seq]
                        cur = len(seq)
                        while cur < ctx + 1:
                            ex = random.choice(pool_ids)
                            parts.append(ex)
                            cur += len(ex)
                        ch = torch.cat(parts)[: ctx + 1]
                    # 25% Fill-in-the-Middle (FIM) objective so subword model learns in-file code completion
                    if fim_ids is not None and len(ch) >= 24 and random.random() < 0.25:
                        fp, fm, fs = fim_ids
                        p1 = random.randint(4, max(5, len(ch) // 3))
                        p2 = random.randint(p1 + 4, max(p1 + 5, (2 * len(ch)) // 3))
                        reordered = torch.cat([
                            torch.tensor([fp], dtype=torch.long),
                            ch[:p1],
                            torch.tensor([fs], dtype=torch.long),
                            ch[p2:],
                            torch.tensor([fm], dtype=torch.long),
                            ch[p1:p2],
                        ])
                        if len(reordered) >= ctx + 1:
                            ch = reordered[: ctx + 1]
                    xs.append(ch[:-1])
                    ys.append(ch[1:])
                xb = torch.stack(xs)
                yb = torch.stack(ys)

                logits = self.model(xb)
                ce = F.cross_entropy(logits.view(-1, self.model.vocab_size), yb.view(-1))
                zl = 1e-4 * (torch.logsumexp(logits.float(), dim=-1) ** 2).mean()
                loss = ce + zl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.2)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

                lv = float(ce.item())
                self.step += 1
                self.tokens_seen += int(xb.numel())
                self.ema_loss = lv if self.ema_loss is None else 0.9 * self.ema_loss + 0.1 * lv
            train_sec = round(time.perf_counter() - t_train0, 2)

            # Sync latest Char EMA weights before fair head-to-head eval on FixedBenchmarkSuite
            with char_trainer.lock:
                ema_snap = {n: t.clone() for n, t in char_trainer.ema.shadow.items()}
            with char_trainer._eval_lock:
                for n, p in char_trainer._eval_model.named_parameters():
                    if n in ema_snap:
                        p.data.copy_(ema_snap[n])
                bpe_eval = self._eval_model_bpb_on_benchmark(self.model, is_bpe=True)
                char_eval = self._eval_model_bpb_on_benchmark(char_trainer._eval_model, is_bpe=False)

            bpe_sample = self.model.generate(self.tokenizer, "Neural networks ", max_new_tokens=28)
            with char_trainer._eval_lock:
                char_sample = char_trainer._eval_model.generate("Neural networks ", max_new_tokens=96)

            winner = "BPE (2048)" if bpe_eval["bpb"] < char_eval["bpb"] else "Char (98)"
            comp = {
                "ran_at": time.time(),
                "train_sec": train_sec,
                "bpe_steps": self.step,
                "bpe_tokens_seen": self.tokens_seen,
                "char_steps": char_trainer.step,
                "char_tokens_seen": char_trainer.tokens_seen,
                "winner_bpb": winner,
                "bpb_diff": round(bpe_eval["bpb"] - char_eval["bpb"], 3),
                "bpe": bpe_eval,
                "char": char_eval,
                "bpe_sample": "Neural networks " + bpe_sample,
                "char_sample": char_sample,
            }
            with self._lock:
                self.last_comparison = comp
                self._save()
                self.status = "ready"
        except Exception as exc:
            with self._lock:
                self.status = "error"
                self.error = str(exc)[:220]
        return self.state_summary()

    def run_comparison_async(self, char_trainer, train_steps: int = 35) -> dict:
        if self.status == "running":
            return {"ok": True, "started": False, "state": self.state_summary()}
        threading.Thread(
            target=self.run_comparison_sync,
            args=(char_trainer, train_steps),
            daemon=True,
        ).start()
        return {"ok": True, "started": True, "state": self.state_summary()}

    def state_summary(self) -> dict:
        return {
            "status": self.status,
            "error": self.error,
            "auto_train": self.auto_train,
            "vocab_size": self.vocab_size,
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "ema_loss": round(self.ema_loss, 4) if self.ema_loss is not None else None,
            "comparison": self.last_comparison,
        }
