"""
lora_engine.py — Live Pure-PyTorch LoRA Fine-Tuning & Curated RAG Engine.

Wraps HuggingFaceTB/SmolLM2-135M-Instruct (~270MB on disk) on CPU with
pure-PyTorch LoRA adapters (q/k/v/o attention projections) so the model starts
instruction-fluent AND continually adapts to curated web + local documents
persisted in KnowledgeArchive, powering grounded RAG Q&A and smart completion.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around a frozen linear layer (zero extra deps)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scaling = alpha / float(r)
        self.enabled = True
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features, dtype=base.weight.dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return out + delta


def _inject_lora(module: nn.Module, r: int = 8, alpha: float = 16.0) -> list[nn.Parameter]:
    lora_params: list[nn.Parameter] = []
    for name, child in list(module.named_children()):
        if name in TARGET_MODULES and isinstance(child, nn.Linear):
            wrapped = LoRALinear(child, r=r, alpha=alpha)
            setattr(module, name, wrapped)
            lora_params.extend([wrapped.lora_a, wrapped.lora_b])
        else:
            lora_params.extend(_inject_lora(child, r=r, alpha=alpha))
    return lora_params


class LiveLoRAEngine:
    """Thread-safe SmolLM2-135M-Instruct + live PyTorch LoRA + Curated RAG."""

    def __init__(self, archive, ckpt_path: Path, model_id: str = MODEL_ID) -> None:
        self.archive = archive
        self.ckpt_path = ckpt_path
        self.model_id = model_id
        self._lock = threading.Lock()

        self.status = "unloaded"   # unloaded | loading | ready | training | error
        self.error = ""
        self.tokenizer = None
        self.model: nn.Module | None = None
        self.lora_params: list[nn.Parameter] = []
        self.optimizer: torch.optim.Optimizer | None = None

        self.step = 0
        self.tokens_seen = 0
        self.last_loss: float | None = None
        self.ema_loss: float | None = None
        self.last_step_ms = 0.0
        self.last_doc = ""
        self.last_source = ""
        self.auto_train = False
        self.loss_history: deque[dict] = deque(maxlen=120)
        self.base_params = 0
        self.adapter_params = 0

        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._batch_train_active = False

    def state_summary(self) -> dict:
        delta_norm = 0.0
        if self.model is not None and self.lora_params:
            with torch.no_grad():
                # Measure learned LoRA B-matrix norm (starts at exact 0.0, grows cleanly with training)
                b_params = [p for n, p in self.model.named_parameters() if ".lora_b" in n]
                sq = sum(float(p.detach().pow(2).sum().item()) for p in b_params)
                delta_norm = round(math.sqrt(sq), 4)
        return {
            "status": self.status,
            "error": self.error,
            "model_id": self.model_id,
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "last_loss": round(self.last_loss, 3) if self.last_loss is not None else None,
            "ema_loss": round(self.ema_loss, 3) if self.ema_loss is not None else None,
            "last_step_ms": round(self.last_step_ms, 1),
            "last_doc": self.last_doc,
            "last_source": self.last_source,
            "auto_train": self.auto_train,
            "base_params": self.base_params,
            "adapter_params": self.adapter_params,
            "adapter_norm": delta_norm,
            "has_ckpt": self.ckpt_path.exists(),
            "loss_history": list(self.loss_history),
        }

    def start_background_loop(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            if not self.auto_train or self.status != "ready":
                time.sleep(0.8)
                continue
            try:
                self.train_one_step()
            except Exception as exc:
                self.error = str(exc)[:180]
            time.sleep(6.0)

    def has_local_cache(self) -> bool:
        slug = "models--" + self.model_id.replace("/", "--")
        hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / slug
        return hub_dir.exists() and (self.ckpt_path.exists() or any(hub_dir.glob("snapshots/*")))

    def load_sync(self) -> dict:
        with self._lock:
            if self.model is not None and self.status in ("ready", "training"):
                return self.state_summary()
            if self.status == "loading":
                return self.state_summary()
            self.status = "loading"
            self.error = ""

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            try:
                tok = AutoTokenizer.from_pretrained(self.model_id, local_files_only=True)
                mdl = AutoModelForCausalLM.from_pretrained(
                    self.model_id, dtype=torch.float32, local_files_only=True
                )
            except OSError:
                tok = AutoTokenizer.from_pretrained(self.model_id)
                mdl = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=torch.float32)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            for p in mdl.parameters():
                p.requires_grad_(False)
            base_cnt = sum(p.numel() for p in mdl.parameters())
            lora_params = _inject_lora(mdl, r=8, alpha=16.0)
            adapter_cnt = sum(p.numel() for p in lora_params)
            opt = torch.optim.AdamW(lora_params, lr=2.5e-4, weight_decay=0.01)

            with self._lock:
                self.tokenizer = tok
                self.model = mdl
                self.lora_params = lora_params
                self.optimizer = opt
                self.base_params = base_cnt
                self.adapter_params = adapter_cnt
                self._load_adapter_ckpt_locked()
                self.status = "ready"
        except Exception as exc:
            with self._lock:
                self.status = "error"
                self.error = str(exc)[:220]
        return self.state_summary()

    def load_async(self) -> dict:
        if self.status in ("loading", "ready", "training"):
            return self.state_summary()
        threading.Thread(target=self.load_sync, daemon=True).start()
        return self.state_summary()

    def _save_adapter_ckpt_locked(self) -> None:
        if self.model is None:
            return
        self.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        lora_state = {
            k: v.detach().cpu().clone()
            for k, v in self.model.state_dict().items()
            if ".lora_" in k
        }
        payload = {
            "model_id": self.model_id,
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "last_loss": self.last_loss,
            "ema_loss": self.ema_loss,
            "loss_history": list(self.loss_history),
            "lora": lora_state,
            "optimizer": self.optimizer.state_dict() if self.optimizer else None,
        }
        tmp = self.ckpt_path.with_suffix(".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, self.ckpt_path)

    def _load_adapter_ckpt_locked(self) -> bool:
        if not self.ckpt_path.exists() or self.model is None:
            return False
        try:
            data = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
            if data.get("model_id") != self.model_id:
                return False
            lora_sd = data.get("lora", {})
            self.model.load_state_dict(lora_sd, strict=False)
            if data.get("optimizer") and self.optimizer:
                try:
                    self.optimizer.load_state_dict(data["optimizer"])
                except Exception:
                    pass
            self.step = int(data.get("step", 0))
            self.tokens_seen = int(data.get("tokens_seen", 0))
            self.last_loss = data.get("last_loss")
            self.ema_loss = data.get("ema_loss")
            self.loss_history = deque(data.get("loss_history", []), maxlen=120)
            return True
        except Exception:
            return False

    def train_one_step(self, source: str | None = None, custom_text: str | None = None) -> dict:
        import random
        if custom_text:
            doc = {"title": "Verified Code Solution", "source": source or "code-verified", "text": custom_text}
            text = custom_text[:2800]
        else:
            target_src = source
            if target_src is None and random.random() < 0.5:
                target_src = random.choice(("github", "stackexchange", "local"))
            docs = self.archive.sample_training_texts(limit=8, source=target_src)
            if not docs and target_src is not None:
                docs = self.archive.sample_training_texts(limit=8, source=None)
            if not docs:
                return {"ok": False, "error": "Archive empty — crawl a page or index local files first."}
            doc = docs[0]
            raw_body = doc["text"][:2800]
            # 25% Fill-in-the-Middle (FIM) code/doc reconstruction objective
            if len(raw_body) >= 320 and random.random() < 0.25:
                p1 = len(raw_body) // 3
                p2 = (2 * len(raw_body)) // 3
                text = (
                    f"Complete the missing middle section for {doc['title']} ({doc['source']}):\n"
                    f"### PREFIX\n{raw_body[:p1]}\n### SUFFIX\n{raw_body[p2:]}\n### MIDDLE\n{raw_body[p1:p2]}"
                )
            else:
                text = f"Title: {doc['title']}\nSource: {doc['source']}\n\n{raw_body}"

        with self._lock:
            if self.model is None or self.tokenizer is None or self.optimizer is None:
                return {"ok": False, "error": "SmolLM2 model is not loaded yet."}
            prev_status = self.status
            self.status = "training"
            t0 = time.perf_counter()
            try:
                enc = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                )
                input_ids = enc["input_ids"]
                if input_ids.shape[1] < 8:
                    return {"ok": False, "error": "Sample too short."}
                self.model.train()
                out = self.model(input_ids=input_ids, labels=input_ids, use_cache=False)
                loss = out.loss
                loss_val = float(loss.item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.lora_params, 1.0)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

                ms = (time.perf_counter() - t0) * 1000.0
                self.step += 1
                self.tokens_seen += int(input_ids.numel())
                self.last_loss = loss_val
                self.ema_loss = loss_val if self.ema_loss is None else 0.85 * self.ema_loss + 0.15 * loss_val
                self.last_step_ms = ms
                self.last_doc = doc["title"][:60]
                self.last_source = doc["source"]
                self.loss_history.append({
                    "step": self.step,
                    "loss": round(loss_val, 3),
                    "ema_loss": round(self.ema_loss, 3),
                })
                if self.step % 5 == 0:
                    self._save_adapter_ckpt_locked()
            finally:
                self.status = "ready" if prev_status in ("ready", "training") else prev_status

        return {"ok": True, "state": self.state_summary()}

    def train_n_steps_async(self, n: int = 6, source: str | None = None) -> dict:
        if self.model is None:
            return {"ok": False, "error": "Load SmolLM2-135M first."}
        if self._batch_train_active:
            return {"ok": True, "started": False, "state": self.state_summary()}
        self._batch_train_active = True

        def _worker() -> None:
            try:
                for _ in range(max(1, min(20, n))):
                    if self._stop_evt.is_set() or self.model is None:
                        break
                    self.train_one_step(source=source)
                    time.sleep(0.05)
                with self._lock:
                    if self.model is not None and self.step > 0:
                        self._save_adapter_ckpt_locked()
            finally:
                self._batch_train_active = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "started": True, "steps_queued": n, "state": self.state_summary()}

    def answer_rag(self, query: str, top_k: int = 4, max_new_tokens: int = 160) -> dict:
        q = query.strip()
        if not q:
            return {"ok": False, "error": "Enter a question."}

        hits = self.archive.search(q, limit=max(top_k, 4), strict=True)
        if not hits:
            return {
                "ok": True,
                "sufficient_evidence": False,
                "evidence_level": "none",
                "answer": (
                    f"Insufficient evidence: the archive does not contain documents matching \"{q}\". "
                    "Use the crawl input or local folder indexer to add sources on this topic first."
                ),
                "citations": [],
                "model_used": "archive-evidence-check",
            }

        best_sim = max(float(h.get("sim", 0.0)) for h in hits)
        sufficient = best_sim >= 0.075
        if not sufficient:
            return {
                "ok": True,
                "sufficient_evidence": False,
                "evidence_level": "weak",
                "best_similarity": round(best_sim, 3),
                "answer": (
                    f"Insufficient strong evidence in the archive for \"{q}\" "
                    f"(highest lexical similarity {best_sim:.2f} < 0.08 threshold). "
                    "Weakly matching archive entries are listed below, or you can crawl a specific topic/URL."
                ),
                "citations": hits[:top_k],
                "model_used": "archive-evidence-check",
            }

        hits = hits[:top_k]
        # Check model readiness cleanly
        with self._lock:
            if self.model is None or self.tokenizer is None:
                bullets = []
                for idx, h in enumerate(hits, start=1):
                    date_lbl = h.get("published_at") or h.get("fetched_iso") or "date unknown"
                    bullets.append(
                        f"[{idx}] {h['title'][:100]} ({h['source']}, {date_lbl}): {h['snippet'][:240]}"
                    )
                return {
                    "ok": True,
                    "sufficient_evidence": True,
                    "evidence_level": "strong" if best_sim >= 0.18 else "moderate",
                    "best_similarity": round(best_sim, 3),
                    "answer": (
                        "Evidence found across archived sources (load SmolLM2-135M for abstractive synthesis):\n\n"
                        + "\n\n".join(bullets)
                    ),
                    "citations": hits,
                    "model_used": "FTS5 + TF-IDF Extractive (SmolLM2 unloaded)",
                }

            t0 = time.perf_counter()
            context_blocks = "\n\n".join(
                f"[{i+1}] ({h['source']} · {h.get('published_at') or h.get('fetched_iso') or 'n.d.'}) {h['title'][:110]}\n{h['snippet'][:480]}"
                for i, h in enumerate(hits[:4])
            )
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Answer the user's question ONLY using the numbered sources below. "
                        "Cite source numbers like [1], [2]. If the provided sources do not contain "
                        "enough evidence to answer reliably, say clearly that the archive lacks sufficient evidence."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Sources:\n{context_blocks}\n\nQuestion: {q}",
                },
            ]
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=2048)
            in_len = inputs["input_ids"].shape[1]

            self.model.eval()
            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.35,
                    top_p=0.90,
                    repetition_penalty=1.12,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            gen_ids = out_ids[0, in_len:]
            answer = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "ok": True,
            "sufficient_evidence": True,
            "evidence_level": "strong" if best_sim >= 0.18 else "moderate",
            "best_similarity": round(best_sim, 3),
            "answer": answer or "(Empty generation — try rephrasing or loading more context.)",
            "citations": hits,
            "model_used": f"SmolLM2-135M + LoRA (step {self.step})",
            "ms": ms,
        }

    def generate_code_solution(self, prompt_sig: str, max_new_tokens: int = 140) -> str:
        """Generate a clean Python implementation for a function signature prompt."""
        with self._lock:
            if self.model is None or self.tokenizer is None:
                return ""
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are an expert Python engineer. Output only runnable Python code inside a single "
                        "```python code block implementing the requested function without extra prose or tests."
                    ),
                },
                {"role": "user", "content": f"Complete this Python function:\n```python\n{prompt_sig}\n```"},
            ]
            prompt_text = (
                self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                + "```python\n"
            )
            inputs = self.tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=1024)
            in_len = inputs["input_ids"].shape[1]
            self.model.eval()
            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.08,
                    stop_strings=["```"],
                    tokenizer=self.tokenizer,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            body = self.tokenizer.decode(out_ids[0, in_len:], skip_special_tokens=True)
            body = body.split("```")[0].strip()
            return f"```python\n{body}\n```" if body else ""

    def code_assist(
        self,
        task: str,
        prompt: str,
        code_context: str = "",
        tests_code: str = "",
        verify: bool = True,
        learn_if_verified: bool = False,
        max_new_tokens: int = 150,
    ) -> dict:
        """Archive-grounded coding assistant with real Python AST & unit-test verification."""
        from code_eval import extract_python_block, inspect_python_ast, verify_python_code

        q = (prompt or "").strip()
        if not q and not code_context.strip():
            return {"ok": False, "error": "Enter a coding task or paste code."}

        task_mode = (task or "generate").lower().strip()
        search_q = f"{q} python code".strip()
        hits = self.archive.search(search_q[:160], limit=3, strict=True)
        refs = "\n\n".join(
            f"[{i+1}] {h['title'][:90]} ({h['source']})\n{h['snippet'][:360]}"
            for i, h in enumerate(hits)
        )

        # Analyze input code AST upfront so assistant has exact diagnostics
        ctx_ast = inspect_python_ast(code_context) if code_context.strip() else None

        with self._lock:
            model_ready = self.model is not None and self.tokenizer is not None

        if not model_ready:
            return {
                "ok": True,
                "model_used": "archive + ast-verifier (SmolLM2 unloaded)",
                "answer": (
                    "Load SmolLM2-135M for AI code synthesis. Meanwhile, archive search and real AST checks ran below."
                ),
                "code": code_context.strip(),
                "input_ast": ctx_ast,
                "verification": verify_python_code(code_context, tests_code) if (verify and code_context.strip()) else None,
                "citations": hits,
            }

        role_prompts = {
            "generate": "Write clean, well-typed, bug-free Python code solving the request.",
            "fix": "Identify the exact bug in the user's code and return the fixed Python implementation.",
            "review": "Review the code for correctness, edge cases, complexity, and improvements.",
            "explain": "Explain clearly step by step how this code works.",
            "complete": "Complete the unfinished code seamlessly without repeating the prefix.",
        }
        sys_msg = (
            f"You are a senior software engineer. {role_prompts.get(task_mode, role_prompts['generate'])} "
            "Include runnable Python inside ```python ... ``` fences when writing or fixing code."
        )
        user_parts = []
        if refs:
            user_parts.append(f"Archive Code References:\n{refs}")
        if code_context.strip():
            user_parts.append(f"Code Context:\n```python\n{code_context[:2500]}\n```")
        if ctx_ast and not ctx_ast["syntax_ok"]:
            user_parts.append(f"Detected Syntax Error: {ctx_ast['error']}")
        if tests_code.strip():
            user_parts.append(f"Unit Tests to Satisfy:\n```python\n{tests_code[:1000]}\n```")
        if q:
            user_parts.append(f"Request: {q}")

        with self._lock:
            assert self.model is not None and self.tokenizer is not None
            t0 = time.perf_counter()
            messages = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": "\n\n".join(user_parts)},
            ]
            pt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(pt, return_tensors="pt", truncation=True, max_length=2048)
            in_len = inputs["input_ids"].shape[1]
            self.model.eval()
            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.25,
                    top_p=0.90,
                    repetition_penalty=1.1,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            raw_ans = self.tokenizer.decode(out_ids[0, in_len:], skip_special_tokens=True).strip()
            ms = round((time.perf_counter() - t0) * 1000.0, 1)

        extracted_code = extract_python_block(raw_ans) if ("```" in raw_ans or "def " in raw_ans) else ""
        verification = None
        learned_step = False
        if verify and extracted_code:
            verification = verify_python_code(extracted_code, tests_code)
            if learn_if_verified and verification.get("syntax_ok") and verification.get("tests_passed"):
                train_sample = f"Task: {q}\n```python\n{extracted_code}\n```"
                res_tr = self.train_one_step(source="code-verified", custom_text=train_sample)
                learned_step = bool(res_tr.get("ok"))

        return {
            "ok": True,
            "task": task_mode,
            "answer": raw_ans,
            "code": extracted_code,
            "input_ast": ctx_ast,
            "verification": verification,
            "learned_verified": learned_step,
            "citations": hits,
            "model_used": f"SmolLM2-135M + LoRA (step {self.step})",
            "ms": ms,
        }

    def smart_complete(self, prefix: str, max_new_tokens: int = 24) -> dict:
        with self._lock:
            if self.model is None or self.tokenizer is None:
                return {"ok": False, "error": "SmolLM2 unloaded"}
            t0 = time.perf_counter()
            inputs = self.tokenizer(prefix[-2048:], return_tensors="pt")
            in_len = inputs["input_ids"].shape[1]
            self.model.eval()
            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.1,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            comp = self.tokenizer.decode(out_ids[0, in_len:], skip_special_tokens=True)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"ok": True, "completion": comp, "ms": ms, "step": self.step, "engine": f"smollm2-lora (s{self.step})"}
