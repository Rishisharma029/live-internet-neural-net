"""Real-time PyTorch neural language model and autonomous internet crawler."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
import ipaddress
import math
import random
import re
import threading
import time
import unicodedata
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
import httpx
import torch
import torch.nn as nn
import torch.nn.functional as F

# Fixed printable ASCII + whitespace + <UNK> vocabulary (98 tokens total)
CHARS = ["\x00", "\n", "\t"] + [chr(i) for i in range(32, 127)]
STOI = {ch: i for i, ch in enumerate(CHARS)}
ITOS = {i: ch for i, ch in enumerate(CHARS)}
VOCAB_SIZE = len(CHARS)

# Node sample indices for 64-dim hidden layers -> 16 visible neurons per layer
VIS_NEURONS = 16
VIS_INDICES = list(range(0, 64, 4))  # 0, 4, 8, ..., 60

PUNCT_MAP = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u00a0": " ",
})


def clean_text(raw: str) -> str:
    """Normalize web text into clean printable ASCII suitable for character modeling."""
    text = unicodedata.normalize("NFKC", raw).translate(PUNCT_MAP)
    text = re.sub(r"[ \t]+", " ", text)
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


def is_safe_public_url(url: str) -> bool:
    """Reject non-HTTP(S) schemes and private/loopback hostnames."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    host = (parsed.hostname or "").lower()
    if not host or host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False
    except ValueError:
        pass
    return True


class CausalSelfAttention(nn.Module):
    """Explicit multi-head causal self-attention with inspectable attention maps."""

    def __init__(self, d_model: int, n_heads: int, ctx_len: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(ctx_len, ctx_len, dtype=torch.bool)).view(1, 1, ctx_len, ctx_len),
        )
        self.last_attn: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, capture: bool = False) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = self.qkv(x).split(dim, dim=2)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        scores = scores.masked_fill(~self.mask[:, :, :seq_len, :seq_len], float("-inf"))
        att = F.softmax(scores, dim=-1)
        if capture:
            self.last_attn = att[0].detach()
        y = (att @ v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.proj(y)


class FeedForward(nn.Module):
    """Two-layer GELU MLP block."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_model * 2, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block exposing attention and MLP intermediate tensors."""

    def __init__(self, d_model: int, n_heads: int, ctx_len: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, ctx_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = FeedForward(d_model)

    def forward(
        self, x: torch.Tensor, capture: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out = x + self.attn(self.ln1(x), capture=capture)
        mlp_out = attn_out + self.mlp(self.ln2(attn_out))
        return mlp_out, attn_out, mlp_out


class InternetNet(nn.Module):
    """Inspectable 2-block causal Transformer trained online on scraped web text."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 64,
        n_heads: int = 4,
        ctx_len: int = 48,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.ctx_len = ctx_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(ctx_len, d_model)
        self.block1 = TransformerBlock(d_model, n_heads, ctx_len)
        self.block2 = TransformerBlock(d_model, n_heads, ctx_len)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self, idx: torch.Tensor, capture: bool = False
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _, seq_len = idx.shape
        pos = torch.arange(0, seq_len, dtype=torch.long, device=idx.device)
        emb = self.tok_emb(idx) + self.pos_emb(pos)

        x1, a1, m1 = self.block1(emb, capture=capture)
        x2, a2, m2 = self.block2(x1, capture=capture)
        h = self.ln_f(x2)
        logits = self.head(h)

        taps: dict[str, torch.Tensor] = {}
        if capture:
            taps = {
                "emb": emb,
                "attn1": a1,
                "mlp1": m1,
                "attn2": a2,
                "mlp2": m2,
            }
            for tensor in taps.values():
                if tensor.requires_grad:
                    tensor.retain_grad()
        return logits, taps

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 120, temperature: float = 0.8) -> str:
        self.eval()
        ids = encode(clean_text(prompt) or "The ")
        idx = torch.tensor([ids[-self.ctx_len :]], dtype=torch.long)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            cond = idx[:, -self.ctx_len :]
            logits, _ = self(cond, capture=False)
            logits = logits[:, -1, :] / max(temperature, 0.15)
            logits[:, 0] = float("-inf")  # never sample <UNK>
            probs = F.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
            generated.append(next_id)
            idx = torch.cat([idx, torch.tensor([[next_id]], dtype=torch.long)], dim=1)
        self.train()
        return "".join(ITOS.get(i, "") for i in generated)


@dataclass
class WebDocument:
    doc_id: int
    url: str
    domain: str
    title: str
    source: str
    text: str
    tokens: torch.Tensor
    fetched_at: float
    times_sampled: int = 0

    def summary(self) -> dict:
        return {
            "id": self.doc_id,
            "url": self.url,
            "domain": self.domain,
            "title": self.title,
            "source": self.source,
            "chars": len(self.text),
            "fetched_at": self.fetched_at,
            "times_sampled": self.times_sampled,
            "preview": self.text[:180],
        }


class WebCorpus:
    """Thread-safe rolling buffer of live scraped internet documents."""

    def __init__(self, max_docs: int = 75) -> None:
        self.lock = threading.Lock()
        self.docs: deque[WebDocument] = deque(maxlen=max_docs)
        self.visited_urls: set[str] = set()
        self.next_id = 1
        self.total_chars_crawled = 0
        self.total_pages_crawled = 0

    def add_document(self, url: str, title: str, source: str, raw_text: str) -> WebDocument | None:
        text = clean_text(raw_text)
        if len(text) < 220:
            return None
        # Keep up to 12,000 chars per page so one giant page doesn't drown out others
        text = text[:12000]
        tok_ids = encode(text)
        if len(tok_ids) < 64:
            return None
        domain = urlparse(url).netloc or source
        with self.lock:
            doc = WebDocument(
                doc_id=self.next_id,
                url=url,
                domain=domain,
                title=title[:120] or domain,
                source=source,
                text=text,
                tokens=torch.tensor(tok_ids, dtype=torch.long),
                fetched_at=time.time(),
            )
            self.next_id += 1
            self.docs.append(doc)
            self.visited_urls.add(url)
            self.total_chars_crawled += len(text)
            self.total_pages_crawled += 1
            return doc

    def sample_batch(self, batch_size: int, ctx_len: int) -> tuple[torch.Tensor, torch.Tensor, WebDocument] | None:
        with self.lock:
            if not self.docs:
                return None
            docs_list = list(self.docs)

        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        primary_doc = docs_list[-1]
        recent_slice = docs_list[-min(4, len(docs_list)) :]

        for b in range(batch_size):
            # Prioritize recent internet discoveries (55%) while replaying older pages (45%)
            if b == 0:
                doc = primary_doc
            elif random.random() < 0.55:
                doc = random.choice(recent_slice)
            else:
                doc = random.choice(docs_list)

            max_start = len(doc.tokens) - ctx_len - 1
            if max_start <= 0:
                continue
            start = random.randint(0, max_start)
            chunk = doc.tokens[start : start + ctx_len + 1]
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
            doc.times_sampled += 1

        if not xs:
            return None
        return torch.stack(xs), torch.stack(ys), primary_doc

    def snapshot_docs(self, limit: int = 24) -> list[dict]:
        with self.lock:
            return [d.summary() for d in reversed(list(self.docs)[-limit:])]

    def clear(self) -> None:
        with self.lock:
            self.docs.clear()
            self.visited_urls.clear()
            self.total_chars_crawled = 0
            self.total_pages_crawled = 0


class AutonomousWebCrawler:
    """Continuously fetches real web content from Wikipedia, Hacker News, outbound links, and user targets."""

    def __init__(self, corpus: WebCorpus) -> None:
        self.corpus = corpus
        self.auto_crawl = True
        self.source_mode = "mixed"  # mixed | wikipedia | hackernews
        self.priority_targets: deque[tuple[str, str]] = deque(maxlen=80)  # (kind, value)
        self.discovered_urls: deque[str] = deque(maxlen=150)
        self.wiki_titles: deque[str] = deque(maxlen=80)
        self.hn_ids: deque[int] = deque(maxlen=100)
        self.events: deque[dict] = deque(maxlen=40)
        self.current_status = "Waiting to crawl"
        self.last_error = ""
        self._client: httpx.AsyncClient | None = None

    def _log(self, status: str, detail: str, url: str = "", ok: bool = True) -> None:
        self.current_status = status
        if not ok:
            self.last_error = detail
        self.events.appendleft({
            "ts": time.time(),
            "status": status,
            "detail": detail,
            "url": url,
            "ok": ok,
        })

    def enqueue_user_input(self, raw_input: str) -> str:
        val = raw_input.strip()
        if not val:
            return "empty"
        if val.startswith(("http://", "https://")) or ("." in val and " " not in val):
            url = val if val.startswith(("http://", "https://")) else f"https://{val}"
            if not is_safe_public_url(url):
                self._log("Blocked", f"Rejected non-public URL: {url}", url, ok=False)
                return "blocked"
            self.priority_targets.appendleft(("url", url))
            self._log("Queued URL", url, url)
            return "url"
        self.priority_targets.appendleft(("topic", val))
        self._log("Queued topic", val)
        return "topic"

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                headers={
                    "User-Agent": "WebNetLiveLearner/1.0 (https://localhost; educational neural network)"
                },
                follow_redirects=True,
                timeout=10.0,
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def fetch_one(self) -> WebDocument | None:
        """Fetch one live document from priority user targets or autonomous web discovery."""
        try:
            if self.priority_targets:
                kind, value = self.priority_targets.popleft()
                if kind == "url":
                    return await self._fetch_html_url(value, source="web")
                return await self._fetch_wikipedia_topic(value)

            mode = self.source_mode
            if mode == "mixed":
                roll = random.random()
                if self.discovered_urls and roll < 0.30:
                    return await self._fetch_html_url(self.discovered_urls.popleft(), source="link")
                if roll < 0.68:
                    return await self._fetch_wikipedia_step()
                return await self._fetch_hackernews_step()
            if mode == "wikipedia":
                return await self._fetch_wikipedia_step()
            return await self._fetch_hackernews_step()
        except Exception as exc:  # noqa: BLE001
            self._log("Fetch error", str(exc)[:140], ok=False)
            return None

    async def _fetch_wikipedia_topic(self, query: str) -> WebDocument | None:
        client = await self._get_client()
        self._log("Searching web", f"Wikipedia search: {query}")
        res = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "opensearch", "search": query, "limit": 5, "format": "json"},
        )
        res.raise_for_status()
        payload = res.json()
        titles = payload[1] if len(payload) > 1 else []
        if not titles:
            self._log("No match", f"No Wikipedia match for '{query}'", ok=False)
            return None
        for extra in titles[1:]:
            self.wiki_titles.appendleft(extra)
        return await self._fetch_wikipedia_article(titles[0], source=f"topic:{query}")

    async def _fetch_wikipedia_step(self) -> WebDocument | None:
        if self.wiki_titles and random.random() < 0.5:
            title = self.wiki_titles.popleft()
            return await self._fetch_wikipedia_article(title, source="wikipedia-link")

        client = await self._get_client()
        self._log("Fetching", "Random Wikipedia article")
        res = await client.get("https://en.wikipedia.org/api/rest_v1/page/random/summary")
        res.raise_for_status()
        title = res.json().get("title")
        if not title:
            return None
        return await self._fetch_wikipedia_article(title, source="wikipedia")

    async def _fetch_wikipedia_article(self, title: str, source: str) -> WebDocument | None:
        client = await self._get_client()
        res = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "prop": "extracts|links|info",
                "inprop": "url",
                "explaintext": 1,
                "pllimit": 12,
                "plnamespace": 0,
                "titles": title,
                "format": "json",
            },
        )
        res.raise_for_status()
        pages = res.json().get("query", {}).get("pages", {})
        for page in pages.values():
            url = page.get("fullurl") or f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
            if url in self.corpus.visited_urls and not source.startswith("topic:"):
                continue
            extract = page.get("extract", "")
            for link in page.get("links", []):
                lt = link.get("title", "")
                if lt and ":" not in lt:
                    self.wiki_titles.append(lt)
            doc = self.corpus.add_document(url=url, title=page.get("title", title), source=source, raw_text=extract)
            if doc:
                self._log("Ingested", f"{doc.title} ({len(doc.text)} chars)", url)
                return doc
        return None

    async def _fetch_hackernews_step(self) -> WebDocument | None:
        client = await self._get_client()
        if not self.hn_ids:
            self._log("Fetching", "Hacker News live stories")
            res = await client.get("https://hacker-news.firebaseio.com/v0/topstories.json")
            res.raise_for_status()
            for sid in res.json()[:60]:
                self.hn_ids.append(sid)

        for _ in range(4):
            if not self.hn_ids:
                break
            sid = self.hn_ids.popleft()
            item_res = await client.get(f"https://hacker-news.firebaseio.com/v0/item/{sid}.json")
            if item_res.status_code != 200:
                continue
            item = item_res.json() or {}
            url = item.get("url", "")
            if url and is_safe_public_url(url) and url not in self.corpus.visited_urls:
                doc = await self._fetch_html_url(url, source="hackernews", fallback_title=item.get("title", ""))
                if doc:
                    return doc
        return await self._fetch_wikipedia_step()

    async def _fetch_html_url(
        self, url: str, source: str = "web", fallback_title: str = ""
    ) -> WebDocument | None:
        if not is_safe_public_url(url):
            return None
        client = await self._get_client()
        self._log("Crawling", url, url)
        res = await client.get(url)
        ctype = res.headers.get("content-type", "").lower()
        if res.status_code >= 400 or ("text/html" not in ctype and "text/plain" not in ctype):
            self._log("Skipped", f"HTTP {res.status_code} ({ctype[:30]})", url, ok=False)
            return None

        if "text/plain" in ctype:
            doc = self.corpus.add_document(url, fallback_title or urlparse(url).netloc, source, res.text)
            if doc:
                self._log("Ingested", f"{doc.title} ({len(doc.text)} chars)", url)
            return doc

        soup = BeautifulSoup(res.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "aside", "form"]):
            tag.decompose()

        title = (soup.title.string.strip() if soup.title and soup.title.string else "") or fallback_title
        chunks = [el.get_text(" ", strip=True) for el in soup.find_all(["h1", "h2", "h3", "p", "li"])]
        body_text = "\n".join(c for c in chunks if len(c) > 25)
        if len(body_text) < 220:
            body_text = soup.get_text("\n", strip=True)

        # Collect a few outbound public HTML links so the network keeps exploring the web
        added_links = 0
        for a in soup.find_all("a", href=True):
            if added_links >= 6:
                break
            nxt = urljoin(url, a["href"]).split("#")[0]
            if (
                nxt != url
                and is_safe_public_url(nxt)
                and nxt not in self.corpus.visited_urls
                and not nxt.endswith((".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".css", ".js"))
            ):
                self.discovered_urls.append(nxt)
                added_links += 1

        doc = self.corpus.add_document(url=url, title=title, source=source, raw_text=body_text)
        if doc:
            self._log("Ingested", f"{doc.title} ({len(doc.text)} chars)", url)
            return doc
        self._log("Skipped", "Insufficient readable text", url, ok=False)
        return None


@dataclass
class LiveTrainer:
    """Runs real PyTorch forward/loss/backward/step training and extracts live network telemetry."""

    corpus: WebCorpus
    crawler: AutonomousWebCrawler
    model: InternetNet = field(default_factory=InternetNet)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.lr = 2.5e-3
        self.batch_size = 16
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)

        self.running = True
        self.speed_mode = "live"  # step | slow | live | turbo
        self._step_once_event = threading.Event()
        self._stop_event = threading.Event()

        self.step = 0
        self.tokens_seen = 0
        self.ema_loss: float | None = None
        self.initial_loss: float | None = None
        self.ema_acc: float = 0.0
        self.last_step_ms = 0.0
        self.loss_history: deque[dict] = deque(maxlen=160)
        self.snapshots: deque[dict] = deque(maxlen=25)
        self.latest_telemetry: dict | None = None
        self.active_prompt = "The "
        self.latest_generation = ""
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def set_lr(self, new_lr: float) -> None:
        with self.lock:
            self.lr = max(1e-4, min(1e-2, new_lr))
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.lr

    def reset_model(self) -> None:
        with self.lock:
            self.model = InternetNet()
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
            self.step = 0
            self.tokens_seen = 0
            self.ema_loss = None
            self.initial_loss = None
            self.ema_acc = 0.0
            self.loss_history.clear()
            self.snapshots.clear()
            self.latest_generation = ""
            self.latest_telemetry = None

    def trigger_single_step(self) -> None:
        self._step_once_event.set()

    def _sleep_for_speed(self) -> float:
        return {
            "step": 0.95,
            "slow": 0.12,
            "live": 0.035,
            "turbo": 0.002,
        }.get(self.speed_mode, 0.035)

    def _loop(self) -> None:
        last_tel_time = 0.0
        while not self._stop_event.is_set():
            single = self._step_once_event.is_set()
            if not self.running and not single:
                time.sleep(0.05)
                continue
            if single:
                self._step_once_event.clear()

            now = time.perf_counter()
            capture = single or self.speed_mode in ("step", "slow") or (now - last_tel_time >= 0.08)
            telemetry = self.train_one_step(capture_telemetry=capture)
            if telemetry is not None:
                self.latest_telemetry = telemetry
                if capture:
                    last_tel_time = now
            else:
                time.sleep(0.15)
                continue

            delay = self._sleep_for_speed()
            if delay > 0 and not single:
                time.sleep(delay)

    def train_one_step(self, capture_telemetry: bool = True) -> dict | None:
        sample = self.corpus.sample_batch(self.batch_size, self.model.ctx_len)
        if sample is None:
            return None
        x, y, doc = sample

        t0 = time.perf_counter()
        with self.lock:
            self.model.train()
            logits, taps = self.model(x, capture=capture_telemetry)
            loss = F.cross_entropy(logits.view(-1, self.model.vocab_size), y.view(-1))
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            layer_stats = self._collect_layer_stats() if capture_telemetry else []
            self.optimizer.step()

            loss_val = float(loss.item())
            preds = logits.argmax(dim=-1)
            acc_val = float((preds == y).float().mean().item())

            self.step += 1
            self.tokens_seen += int(x.numel())
            self.ema_loss = loss_val if self.ema_loss is None else 0.92 * self.ema_loss + 0.08 * loss_val
            if self.initial_loss is None:
                self.initial_loss = loss_val
            self.ema_acc = acc_val if self.step == 1 else 0.92 * self.ema_acc + 0.08 * acc_val
            self.last_step_ms = (time.perf_counter() - t0) * 1000.0

            if (
                self.step == 1
                or self.step % 15 == 0
                or (capture_telemetry and (not self.loss_history or self.step - self.loss_history[-1]["step"] >= 5))
            ):
                if not self.loss_history or self.loss_history[-1]["step"] != self.step:
                    self.loss_history.append({
                        "step": self.step,
                        "loss": round(loss_val, 4),
                        "ema_loss": round(self.ema_loss, 4),
                        "acc": round(self.ema_acc * 100.0, 2),
                    })

            if self.step in (1, 25, 75, 150, 300) or self.step % 250 == 0:
                seed_text = doc.text[:24].strip() or self.active_prompt
                sample_gen = self.model.generate(seed_text, max_new_tokens=96, temperature=0.8)
                self.latest_generation = sample_gen
                self.snapshots.appendleft({
                    "step": self.step,
                    "loss": round(self.ema_loss, 3),
                    "topic": doc.title[:48],
                    "prompt": seed_text,
                    "output": sample_gen,
                })

            if not capture_telemetry:
                return None

            return self._build_telemetry_payload(x, y, logits, taps, layer_stats, doc, loss_val, acc_val)

    def _collect_layer_stats(self) -> list[dict]:
        layers = [
            ("Token Emb", self.model.tok_emb.weight),
            ("Attn 1", self.model.block1.attn.proj.weight),
            ("MLP 1", self.model.block1.mlp.fc2.weight),
            ("Attn 2", self.model.block2.attn.proj.weight),
            ("MLP 2", self.model.block2.mlp.fc2.weight),
            ("LM Head", self.model.head.weight),
        ]
        stats: list[dict] = []
        for name, param in layers:
            w_norm = float(param.detach().norm().item())
            g_norm = float(param.grad.detach().norm().item()) if param.grad is not None else 0.0
            stats.append({
                "name": name,
                "shape": list(param.shape),
                "weight_norm": round(w_norm, 3),
                "grad_norm": round(g_norm, 4),
                "update_ratio": round((self.lr * g_norm) / max(w_norm, 1e-6), 6),
            })
        return stats

    def _extract_edges(self, weight: torch.Tensor, in_idx: list[int], out_idx: list[int]) -> list[list[float]]:
        with torch.no_grad():
            sub = weight[out_idx][:, in_idx]
            return [[round(float(v), 4) for v in row] for row in sub]

    def _build_telemetry_payload(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        logits: torch.Tensor,
        taps: dict[str, torch.Tensor],
        layer_stats: list[dict],
        doc: WebDocument,
        loss_val: float,
        acc_val: float,
    ) -> dict:
        ctx_ids = [int(i) for i in x[0].tolist()]
        target_id = int(y[0, -1].item())
        ctx_chars = [ITOS.get(i, "") for i in ctx_ids]
        ctx_display = "".join(ctx_chars)

        with torch.no_grad():
            probs = F.softmax(logits[0, -1], dim=-1)
            top_vals, top_ids = torch.topk(probs, 8)
            top_preds = [
                {
                    "id": int(tid.item()),
                    "char": display_char(int(tid.item())),
                    "prob": round(float(pval.item()), 4),
                    "is_target": int(tid.item()) == target_id,
                }
                for pval, tid in zip(top_vals, top_ids)
            ]

            layer_keys = ["emb", "attn1", "mlp1", "attn2", "mlp2"]
            nodes: dict[str, dict] = {}
            for key in layer_keys:
                t = taps[key]
                acts = [round(float(t[0, -1, i].item()), 4) for i in VIS_INDICES]
                grads = (
                    [round(float(t.grad[0, -1, i].item()), 5) for i in VIS_INDICES]
                    if t.grad is not None
                    else [0.0] * len(VIS_INDICES)
                )
                nodes[key] = {"acts": acts, "grads": grads}

            # Real synaptic weight slices between consecutive visualized layers
            mlp1_eff = self.model.block1.mlp.fc2.weight @ self.model.block1.mlp.fc1.weight
            mlp2_eff = self.model.block2.mlp.fc2.weight @ self.model.block2.mlp.fc1.weight
            edges = {
                "emb_attn1": self._extract_edges(self.model.block1.attn.proj.weight, VIS_INDICES, VIS_INDICES),
                "attn1_mlp1": self._extract_edges(mlp1_eff, VIS_INDICES, VIS_INDICES),
                "mlp1_attn2": self._extract_edges(self.model.block2.attn.proj.weight, VIS_INDICES, VIS_INDICES),
                "attn2_mlp2": self._extract_edges(mlp2_eff, VIS_INDICES, VIS_INDICES),
                "mlp2_out": self._extract_edges(
                    self.model.head.weight, VIS_INDICES, [p["id"] for p in top_preds]
                ),
            }

            # Real attention weights (last 16 chars of active sequence across 4 heads)
            att1 = self.model.block1.attn.last_attn
            att2 = self.model.block2.attn.last_attn
            tail = min(16, len(ctx_ids))
            attn_payload = {}
            if att1 is not None and att2 is not None:
                attn_payload = {
                    "chars": [display_char(i) for i in ctx_ids[-tail:]],
                    "block1": [[[round(float(v), 3) for v in row] for row in head[-tail:, -tail:]] for head in att1],
                    "block2": [[[round(float(v), 3) for v in row] for row in head[-tail:, -tail:]] for head in att2],
                }

        return {
            "type": "telemetry",
            "running": self.running,
            "speed_mode": self.speed_mode,
            "lr": self.lr,
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "step_ms": round(self.last_step_ms, 2),
            "loss": round(loss_val, 4),
            "ema_loss": round(self.ema_loss or loss_val, 4),
            "initial_loss": round(self.initial_loss or loss_val, 4),
            "perplexity": round(math.exp(min(self.ema_loss or loss_val, 10.0)), 2),
            "acc": round(acc_val * 100.0, 1),
            "ema_acc": round(self.ema_acc * 100.0, 1),
            "param_count": sum(p.numel() for p in self.model.parameters()),
            "context_window": ctx_display,
            "input_tail": [display_char(i) for i in ctx_ids[-8:]],
            "target_char": display_char(target_id),
            "target_prob": round(float(probs[target_id].item()), 4),
            "top_preds": top_preds,
            "nodes": nodes,
            "edges": edges,
            "layer_stats": layer_stats,
            "attention": attn_payload,
            "loss_history": list(self.loss_history),
            "active_doc": doc.summary(),
            "crawler": {
                "auto_crawl": self.crawler.auto_crawl,
                "source_mode": self.crawler.source_mode,
                "status": self.crawler.current_status,
                "total_pages": self.corpus.total_pages_crawled,
                "total_chars": self.corpus.total_chars_crawled,
                "queue_size": len(self.crawler.priority_targets) + len(self.crawler.discovered_urls),
                "docs": self.corpus.snapshot_docs(18),
                "events": list(self.crawler.events)[:12],
            },
            "snapshots": list(self.snapshots)[:12],
        }

    def inspect_prompt(self, prompt: str, max_new_tokens: int = 110, temperature: float = 0.8) -> dict:
        self.active_prompt = prompt
        cleaned = clean_text(prompt) or " "
        ids = encode(cleaned)[-self.model.ctx_len :]
        x = torch.tensor([ids], dtype=torch.long)

        with self.lock:
            self.model.eval()
            with torch.no_grad():
                logits, _ = self.model(x, capture=False)
                probs = F.softmax(logits[0, -1], dim=-1)
                top_vals, top_ids = torch.topk(probs, 8)
                top_next = [
                    {"char": display_char(int(tid.item())), "prob": round(float(pv.item()), 4)}
                    for pv, tid in zip(top_vals, top_ids)
                ]
            completion = self.model.generate(cleaned, max_new_tokens=max_new_tokens, temperature=temperature)
            self.latest_generation = completion
            self.model.train()

        return {
            "prompt": prompt,
            "completion": completion,
            "top_next": top_next,
            "step": self.step,
        }
