"""
curated.py — Seven professional curated data sources for neural network training.

Sources (all public, no API key required):
  1. Project Gutenberg  — classic English literature (gutendex.com REST API)
  2. arXiv              — CS/AI/ML/physics paper abstracts (export.arxiv.org)
  3. Stack Exchange     — top-voted programming Q&A (api.stackexchange.com)
  4. Wikipedia          — encyclopedic full-text articles
  5. Standard Ebooks    — public-domain books, cleaner than raw Gutenberg
  6. OpenAlex           — research paper abstracts across all disciplines
  7. GitHub READMEs     — popular ML/AI repositories
  8. BBC / Reuters RSS  — real-time news text
"""

from __future__ import annotations

import asyncio
import html
import random
import re
import time
import xml.etree.ElementTree as ET
from collections import deque

import httpx

from brain_v2 import WebCorpus, WebDocument
from robots_crawler import RobotsWebCrawler, USER_AGENT as UA, is_safe_public_url

# Top ML/AI/Systems GitHub repos whose READMEs contain high-quality technical English
ML_REPOS = [
    "karpathy/nanoGPT", "karpathy/minGPT", "karpathy/makemore",
    "huggingface/transformers", "openai/whisper",
    "lucidrains/x-transformers", "lucidrains/vit-pytorch",
    "microsoft/DeepSpeed", "Lightning-AI/pytorch-lightning",
    "pytorch/pytorch", "google/jax",
    "AUTOMATIC1111/stable-diffusion-webui",
    "openai/CLIP", "CompVis/stable-diffusion",
    "facebookresearch/llama", "EleutherAI/gpt-neox",
    "BerriAI/litellm", "guidance-ai/guidance",
    "run-llama/llama_index", "langchain-ai/langchain",
    "invoke-ai/InvokeAI", "ggerganov/llama.cpp",
    "mlc-ai/mlc-llm", "apple/corenet",
    "tiangolo/fastapi", "pydantic/pydantic", "encode/httpx", "encode/uvicorn",
    "pallets/flask", "django/django", "pytest-dev/pytest", "scikit-learn/scikit-learn",
    "numpy/numpy", "scipy/scipy", "pandas-dev/pandas", "duckdb/duckdb",
    "ClickHouse/ClickHouse", "postgres/postgres", "redis/redis", "sqlite/sqlite",
    "rust-lang/rust", "tokio-rs/tokio", "serde-rs/serde", "golang/go",
    "kubernetes/kubernetes", "docker/compose", "torvalds/linux", "git/git",
    "llvm/llvm-project", "vllm-project/vllm", "sgl-project/sglang",
]

ARXIV_CATS = [
    "cs.AI", "cs.LG", "cs.CL", "cs.NE", "cs.CV",
    "stat.ML", "cs.RO", "math.OC", "physics.comp-ph", "quant-ph",
]

SE_TAG_SETS = [
    "python;machine-learning", "deep-learning;neural-network",
    "pytorch;neural-network", "natural-language-processing",
    "computer-vision;convolutional-neural-network",
    "python;numpy;pandas", "algorithms;graph-theory",
    "mathematics;linear-algebra", "statistics;probability",
    "reinforcement-learning", "data-science;feature-engineering",
    "python;scikit-learn", "bert;transformers;nlp",
    "python;asyncio", "rust;memory-management", "go;concurrency",
    "sql;query-optimization", "linux;kernel", "docker;kubernetes",
    "c++;templates", "typescript;generics", "fastapi;pydantic",
]

NEWS_RSS = [
    "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    "https://feeds.npr.org/1001/rss.xml",
    "https://feeds.npr.org/1019/rss.xml",
    "https://www.nasa.gov/rss/dyn/breaking_news.rss",
    "https://news.mit.edu/rss/topic/artificial-intelligence2",
    "https://feeds.arstechnica.com/arstechnica/technology-lab",
]

SOURCE_DOMAIN_MAP = {
    "arxiv":         "Science & AI",
    "openalex":      "Science & AI",
    "europepmc":     "Science & AI",
    "wikipedia":     "Encyclopedia",
    "news":          "Encyclopedia",
    "web":           "Encyclopedia",
    "stackexchange": "Code & Tech",
    "github":        "Code & Tech",
    "gutenberg":     "Literature",
}


def _is_safe(url: str) -> bool:
    return is_safe_public_url(url)


def _strip_html(raw: str) -> str:
    text = re.sub(r"<[^>]{1,400}>", " ", raw)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_gutenberg(raw: str) -> str:
    """Remove Gutenberg boilerplate header/footer."""
    for marker in ("*** START OF THE PROJECT", "*** START OF THIS PROJECT"):
        idx = raw.upper().find(marker)
        if idx != -1:
            raw = raw[idx + 100:]
            break
    for marker in ("*** END OF THE PROJECT", "*** END OF THIS PROJECT"):
        idx = raw.upper().find(marker)
        if idx != -1:
            raw = raw[:idx]
            break
    return raw


class CuratedCrawler:
    """
    Autonomous crawler cycling through 7 high-quality curated sources.
    Compatible with AutonomousWebCrawler interface expected by server.py.
    """

    SOURCE_WEIGHTS = {
        "web":           2.4,   # robots.txt-compliant open web + public sitemaps + live articles
        "arxiv":         2.2,   # ML/science density (latest papers first)
        "wikipedia":     2.0,   # encyclopedic full text
        "openalex":      2.0,   # research abstracts (latest + high-cited)
        "stackexchange": 2.1,   # technical Q&A
        "europepmc":     1.5,   # peer-reviewed science papers
        "github":        1.8,   # ML & systems README docs
        "gutenberg":     1.2,   # classic English literature
        "news":          1.4,   # real-time tech/science news
    }

    def __init__(self, corpus: WebCorpus) -> None:
        self.corpus         = corpus
        self.auto_crawl     = True
        self.source_mode    = "curated+robots"
        self.priority_targets: deque[tuple[str, str]] = deque(maxlen=80)
        self.discovered_urls: deque[str]              = deque(maxlen=60)

        self.events: deque[dict]       = deque(maxlen=50)
        self.current_status            = "Starting robots.txt + curated crawl"
        self.source_counts: dict[str, int] = {k: 0 for k in self.SOURCE_WEIGHTS}
        self.enabled_sources: set[str]     = set(self.SOURCE_WEIGHTS.keys())
        self.source_health: dict[str, dict] = {
            k: {"ok": 0, "err": 0, "streak_err": 0, "cooldown_until": 0.0, "last_err": ""}
            for k in self.SOURCE_WEIGHTS
        }
        self._domain_boosts: dict[str, float] = {
            "Science & AI": 1.0,
            "Encyclopedia": 1.0,
            "Code & Tech": 1.0,
            "Literature": 1.0,
        }

        self._client: httpx.AsyncClient | None = None
        self.robots = RobotsWebCrawler(
            log_fn=self._log,
            ingest_fn=self._ingest,
            is_visited_fn=lambda u: u in self.corpus.visited_urls,
            is_blocked_fn=lambda u: self.corpus.is_blocked(u),
        )

        # State per source
        self._wiki_titles: deque[str] = deque(maxlen=120)
        self._gutenberg_pages_tried: set[int] = set()
        self._arxiv_start              = 0
        self._se_page                  = 1
        self._github_pool              = list(ML_REPOS)
        random.shuffle(self._github_pool)
        self._openalex_cursor: str | None = None

    # ------------------------------------------------------------------
    # Public interface (matches AutonomousWebCrawler)
    # ------------------------------------------------------------------

    def robots_stats(self) -> dict:
        return self.robots.stats()

    def reset_run_counter(self) -> None:
        self.robots.reset_run()

    async def _fetch_web(self, client: httpx.AsyncClient) -> list[WebDocument]:
        docs = await self.robots.fetch_next(client)
        return docs or []

    def toggle_source(self, source: str, enabled: bool | None = None) -> list[str]:
        if source not in self.SOURCE_WEIGHTS:
            return sorted(self.enabled_sources)
        if enabled is None:
            enabled = source not in self.enabled_sources
        if enabled:
            self.enabled_sources.add(source)
        elif len(self.enabled_sources) > 1:
            self.enabled_sources.discard(source)
        return sorted(self.enabled_sources)

    def enqueue_user_input(self, raw_input: str) -> str:
        val = raw_input.strip()
        if not val:
            return "empty"
        if val.startswith(("http://", "https://")) or ("." in val and " " not in val):
            url = val if "://" in val else f"https://{val}"
            if not _is_safe(url):
                self._log("Blocked", f"Non-public URL rejected: {url}", ok=False)
                return "blocked"
            self.priority_targets.appendleft(("url", url))
            self._log("Queued URL", url, url=url)
            return "url"
        # Queue both arXiv search + Wikipedia search for topic queries
        self.priority_targets.appendleft(("arxiv_topic", val))
        self.priority_targets.appendleft(("topic", val))
        self._log("Queued topic", f"{val} (Wiki + arXiv)")
        return "topic"

    async def fetch_one(self) -> WebDocument | None:
        client = await self._get_client()
        try:
            if self.priority_targets:
                kind, value = self.priority_targets.popleft()
                if kind == "url":
                    return await self._fetch_html(client, value, source="user-url")
                if kind == "arxiv_topic":
                    docs = await self._fetch_arxiv_topic(client, value)
                    return docs[0] if docs else None
                return await self._fetch_wiki_topic(client, value)

            source = self._pick_source()
            handler = getattr(self, f"_fetch_{source}", None)
            if handler:
                h = self.source_health.get(source)
                try:
                    docs = await handler(client)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if h:
                        h["err"] += 1
                        h["streak_err"] += 1
                        h["last_err"] = str(exc)[:100]
                        h["cooldown_until"] = time.time() + min(120.0, 12.0 * (2 ** min(3, h["streak_err"] - 1)))
                    self._log("Error", f"[{source}] {str(exc)[:130]}", ok=False)
                    return None
                if docs:
                    if h:
                        h["ok"] += len(docs)
                        h["streak_err"] = 0
                        h["cooldown_until"] = 0.0
                    return docs[0]
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._log("Error", str(exc)[:160], ok=False)
        return None

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def set_domain_boosts(self, domain_rows: list[dict]) -> dict[str, float]:
        """Adaptive benchmark curriculum: increase crawl focus on lagging domains (1.0x - 2.4x)."""
        losses = [float(r["loss"]) for r in domain_rows if r.get("loss") is not None]
        if not losses:
            return dict(self._domain_boosts)
        best = min(losses)
        new_boosts = dict(self._domain_boosts)
        for r in domain_rows:
            dom = r.get("domain")
            lv = r.get("loss")
            if dom and lv is not None:
                gap = max(0.0, float(lv) - best)
                new_boosts[dom] = round(min(2.4, 1.0 + gap * 1.8), 2)
        self._domain_boosts = new_boosts
        return dict(self._domain_boosts)

    def _pick_source(self) -> str:
        now = time.time()
        web_capped = self.robots.pages_in_run >= self.robots.max_pages_per_run
        candidates = [
            s for s in self.SOURCE_WEIGHTS
            if s in self.enabled_sources
            and self.source_health[s]["cooldown_until"] <= now
            and not (web_capped and s == "web")
        ]
        if not candidates:
            candidates = [
                s for s in self.SOURCE_WEIGHTS
                if s in self.enabled_sources and not (web_capped and s == "web")
            ] or list(self.SOURCE_WEIGHTS)
        weights = [
            self.SOURCE_WEIGHTS[s] * self._domain_boosts.get(SOURCE_DOMAIN_MAP.get(s, "Encyclopedia"), 1.0)
            for s in candidates
        ]
        return random.choices(candidates, weights=weights, k=1)[0]

    def _log(self, status: str, detail: str, url: str = "", ok: bool = True) -> None:
        self.current_status = status
        self.events.appendleft({
            "ts": time.time(), "status": status,
            "detail": detail, "url": url, "ok": ok,
        })

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                headers={
                    "User-Agent": UA,
                    "Accept-Language": "en-US,en;q=0.9",
                },
                follow_redirects=True, timeout=12.0,
            )
        return self._client

    def _ingest(
        self,
        url: str,
        title: str,
        source: str,
        raw: str,
        published_at: str = "",
        license_name: str = "",
    ) -> WebDocument | None:
        default_licenses = {
            "wikipedia": "CC BY-SA 4.0",
            "gutenberg": "Public Domain (US)",
            "arxiv": "arXiv License / CC",
            "stackexchange": "CC BY-SA 4.0",
        }
        eff_lic = license_name or default_licenses.get(source, "Unknown / Attribution-Required")
        doc = self.corpus.add_document(
            url=url,
            title=title,
            source=source,
            raw_text=raw,
            published_at=published_at,
            license_name=eff_lic,
        )
        if doc:
            self.source_counts[source] = self.source_counts.get(source, 0) + 1
            self._log("Ingested", f"[{source}] {title[:55]} · q={doc.quality:.2f}", url)
        return doc

    # ------------------------------------------------------------------
    # Source 1: Project Gutenberg + Wikisource Classic Literature
    # ------------------------------------------------------------------

    async def _fetch_gutenberg(self, client: httpx.AsyncClient) -> list[WebDocument]:
        if len(self._gutenberg_pages_tried) >= 55:
            self._gutenberg_pages_tried.clear()
        page = random.randint(1, 60)
        while page in self._gutenberg_pages_tried and len(self._gutenberg_pages_tried) < 55:
            page = random.randint(1, 60)
        self._gutenberg_pages_tried.add(page)

        results: list[WebDocument] = []
        try:
            self._log("Fetching", f"Project Gutenberg page {page}")
            res = await client.get(
                "https://gutendex.com/books/",
                params={"mime_type": "text/plain", "languages": "en", "page": page},
                timeout=8.0,
            )
            res.raise_for_status()
            books = res.json().get("results", [])
            random.shuffle(books)

            for book in books[:4]:
                if len(results) >= 1:
                    break
                title = book.get("title", "")
                authors = [a.get("name", "") for a in book.get("authors", [])]
                full_title = f"{title} — {', '.join(authors[:2]) or 'Unknown'}"
                formats = book.get("formats", {})
                txt_url = next(
                    (v for k, v in formats.items() if "text/plain" in k and v and "www.gutenberg.org" not in v),
                    next((v for k, v in formats.items() if "text/plain" in k and v), None),
                )
                if not txt_url or not _is_safe(txt_url) or txt_url in self.corpus.visited_urls:
                    continue
                try:
                    self._log("Downloading", f"Gutenberg: {title[:40]}", txt_url)
                    r = await client.get(txt_url, timeout=10.0)
                    r.raise_for_status()
                    raw = _clean_gutenberg(r.text)
                    if len(raw) > 16000:
                        off = random.randint(0, len(raw) - 16000)
                        raw = raw[off: off + 16000]
                    doc = self._ingest(txt_url, full_title, "gutenberg", raw)
                    if doc:
                        results.append(doc)
                except Exception:
                    continue
        except Exception:
            pass

        if results:
            return results

        # Reliable fast fallback: classic English works from Wikisource MediaWiki API
        self._log("Fetching", "Wikisource classic prose")
        r = await client.get(
            "https://en.wikisource.org/w/api.php",
            params={
                "action": "query", "generator": "random", "grnnamespace": 0, "grnlimit": 3,
                "prop": "extracts|info", "inprop": "url", "explaintext": 1, "format": "json",
            },
        )
        r.raise_for_status()
        for page_obj in r.json().get("query", {}).get("pages", {}).values():
            url = page_obj.get("fullurl") or ""
            extract = page_obj.get("extract", "")
            title = page_obj.get("title", "Wikisource Work")
            if url and len(extract) >= 400:
                doc = self._ingest(url, title, "gutenberg", extract)
                if doc:
                    results.append(doc)
        return results

    # ------------------------------------------------------------------
    # Source 2: arXiv CS / ML / AI papers
    # ------------------------------------------------------------------

    def _parse_arxiv_atom(self, xml_text: str, shuffle: bool = True, limit: int = 5) -> list[WebDocument]:
        results: list[WebDocument] = []
        try:
            root    = ET.fromstring(xml_text)
            ns      = {"a": "http://www.w3.org/2005/Atom"}
            entries = root.findall("a:entry", ns)
            if shuffle:
                random.shuffle(entries)
            for entry in entries[:limit]:
                t_el  = entry.find("a:title",   ns)
                s_el  = entry.find("a:summary", ns)
                id_el = entry.find("a:id",      ns)
                pub_el = entry.find("a:published", ns)
                if t_el is None or s_el is None:
                    continue
                title    = re.sub(r"\s+", " ", t_el.text or "").strip()
                abstract = re.sub(r"\s+", " ", s_el.text or "").strip()
                url      = (id_el.text or "").strip()
                pub_date = (pub_el.text or "").strip()[:10] if pub_el is not None else ""
                authors  = [
                    n_el.text
                    for a in entry.findall("a:author", ns)
                    for n_el in [a.find("a:name", ns)]
                    if n_el is not None and n_el.text
                ]
                cats_found = [
                    c.attrib.get("term", "")
                    for c in entry.findall("a:category", ns)
                ]
                body = (
                    f"Title: {title}\n"
                    f"Authors: {', '.join(authors[:4])}\n"
                    f"Categories: {', '.join(cats_found[:4])}\n\n"
                    f"Abstract:\n{abstract}"
                )
                doc = self._ingest(url, title, "arxiv", body, published_at=pub_date)
                if doc:
                    results.append(doc)
        except ET.ParseError:
            pass
        return results

    async def _fetch_arxiv(self, client: httpx.AsyncClient) -> list[WebDocument]:
        cats  = random.sample(ARXIV_CATS, min(3, len(ARXIV_CATS)))
        query = " OR ".join(f"cat:{c}" for c in cats)
        # Prioritize newest submitted papers (start=0) 75% of the time for real-time knowledge
        start = 0 if random.random() < 0.75 else random.randint(10, 400)
        self._log("Fetching", f"arXiv latest: {', '.join(cats)}")

        res = await client.get(
            "https://export.arxiv.org/api/query",
            params={
                "search_query": query,
                "start":        start,
                "max_results":  12,
                "sortBy":       "submittedDate",
                "sortOrder":    "descending",
            },
        )
        res.raise_for_status()
        return self._parse_arxiv_atom(res.text, shuffle=(start > 0), limit=5)

    async def _fetch_arxiv_topic(self, client: httpx.AsyncClient, query: str) -> list[WebDocument]:
        clean_q = re.sub(r"[^\w\s-]", " ", query).strip()
        if not clean_q:
            return []
        self._log("Searching", f"arXiv topic: {clean_q[:40]}")
        res = await client.get(
            "https://export.arxiv.org/api/query",
            params={
                "search_query": f"all:{clean_q}",
                "start":        0,
                "max_results":  6,
                "sortBy":       "relevance",
            },
        )
        res.raise_for_status()
        return self._parse_arxiv_atom(res.text, shuffle=False, limit=3)

    # ------------------------------------------------------------------
    # Source 3: Stack Exchange (Stack Overflow top-voted Q&A)
    # ------------------------------------------------------------------

    async def _fetch_stackexchange(self, client: httpx.AsyncClient) -> list[WebDocument]:
        tags = random.choice(SE_TAG_SETS)
        # StackExchange API v2.3 rejects unauthenticated requests for page > 25 with HTTP 400
        page = random.randint(1, 25)
        self._log("Fetching", f"StackOverflow: {tags}")

        res = await client.get(
            "https://api.stackexchange.com/2.3/questions",
            params={
                "order":    "desc",
                "sort":     "votes",
                "site":     "stackoverflow",
                "filter":   "withbody",
                "tagged":   tags,
                "pagesize": 8,
                "page":     page,
            },
        )
        res.raise_for_status()

        results: list[WebDocument] = []
        for item in res.json().get("items", [])[:4]:
            qtitle = html.unescape(item.get("title", ""))
            body   = _strip_html(item.get("body", ""))
            url    = item.get("link", f"https://stackoverflow.com/q/{item.get('question_id')}")
            text   = f"Question: {qtitle}\n\n{body}"
            doc    = self._ingest(url, qtitle, "stackexchange", text)
            if doc:
                results.append(doc)

        return results

    # ------------------------------------------------------------------
    # Source 4: Wikipedia (full article text via MediaWiki API)
    # ------------------------------------------------------------------

    async def _fetch_wikipedia(self, client: httpx.AsyncClient) -> list[WebDocument]:
        if self._wiki_titles and random.random() < 0.6:
            title = self._wiki_titles.popleft()
            return await self._fetch_wiki_article(client, title)

        self._log("Fetching", "Random Wikipedia articles")
        r = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action":      "query",
                "generator":   "random",
                "grnnamespace": 0,
                "grnlimit":    3,
                "prop":        "extracts|links|info",
                "inprop":      "url",
                "explaintext": 1,
                "pllimit":     15,
                "plnamespace": 0,
                "format":      "json",
            },
        )
        r.raise_for_status()
        pages = r.json().get("query", {}).get("pages", {})
        results: list[WebDocument] = []
        for page in pages.values():
            title   = page.get("title", "")
            url     = page.get("fullurl") or f"https://en.wikipedia.org/wiki/{title}"
            extract = page.get("extract", "")
            for link in page.get("links", []):
                lt = link.get("title", "")
                if lt and ":" not in lt:
                    self._wiki_titles.append(lt)
            doc = self._ingest(url, title, "wikipedia", extract)
            if doc:
                results.append(doc)
        return results

    async def _fetch_wiki_topic(self, client: httpx.AsyncClient, query: str) -> WebDocument | None:
        self._log("Searching", f"Wikipedia: {query}")
        res = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "opensearch", "search": query, "limit": 5, "format": "json"},
        )
        res.raise_for_status()
        payload = res.json()
        titles  = payload[1] if len(payload) > 1 else []
        if not titles:
            return None
        for extra in titles[1:]:
            self._wiki_titles.appendleft(extra)
        docs = await self._fetch_wiki_article(client, titles[0])
        return docs[0] if docs else None

    async def _fetch_wiki_article(
        self, client: httpx.AsyncClient, title: str
    ) -> list[WebDocument]:
        res = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action":     "query",
                "prop":       "extracts|links|info",
                "inprop":     "url",
                "explaintext": 1,
                "pllimit":    15,
                "plnamespace": 0,
                "titles":     title,
                "format":     "json",
            },
        )
        res.raise_for_status()
        pages   = res.json().get("query", {}).get("pages", {})
        results: list[WebDocument] = []
        for page in pages.values():
            url     = page.get("fullurl") or f"https://en.wikipedia.org/wiki/{title}"
            extract = page.get("extract", "")
            # Queue linked Wikipedia articles for future fetches
            for link in page.get("links", []):
                lt = link.get("title", "")
                if lt and ":" not in lt:
                    self._wiki_titles.append(lt)
            doc = self._ingest(url, page.get("title", title), "wikipedia", extract)
            if doc:
                results.append(doc)
        return results

    # ------------------------------------------------------------------
    # Source 5: Europe PMC (peer-reviewed biomedical/AI/science papers)
    # ------------------------------------------------------------------

    async def _fetch_europepmc(self, client: httpx.AsyncClient) -> list[WebDocument]:
        topics = [
            "neural network", "machine learning", "artificial intelligence",
            "neuroscience", "genetics genome", "quantum mechanics",
            "climate science", "structural biology",
        ]
        q = random.choice(topics)
        page = random.randint(1, 25)
        self._log("Fetching", f"Europe PMC: {q} (p.{page})")
        res = await client.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={"query": q, "format": "json", "pageSize": 10, "page": page, "resultType": "core"},
        )
        res.raise_for_status()
        items = res.json().get("resultList", {}).get("result", [])
        random.shuffle(items)
        results: list[WebDocument] = []
        for item in items[:5]:
            title = item.get("title") or ""
            abstract = _strip_html(item.get("abstractText") or "")
            if not abstract or len(abstract) < 300:
                continue
            pmid = item.get("pmid") or item.get("id") or ""
            url = f"https://europepmc.org/article/MED/{pmid}" if pmid else f"https://europepmc.org/search?query={q}"
            authors = item.get("authorString") or ""
            journal = item.get("journalTitle") or ""
            pub_date = str(item.get("firstPublicationDate") or item.get("pubYear") or "")[:10]
            body = (
                f"Title: {title}\n"
                f"Authors: {authors}\n"
                f"Journal: {journal}\n\n"
                f"Abstract:\n{abstract}"
            )
            doc = self._ingest(url, title, "europepmc", body, published_at=pub_date)
            if doc:
                results.append(doc)
        return results

    # ------------------------------------------------------------------
    # Source 6: OpenAlex (research paper metadata & abstracts)
    # ------------------------------------------------------------------

    async def _fetch_openalex(self, client: httpx.AsyncClient) -> list[WebDocument]:
        # Sample from broad disciplines
        concept_ids = [
            "C41008148",   # Computer Science
            "C154945302",  # Artificial Intelligence
            "C2522767166", # Data Science
            "C33923547",   # Mathematics
            "C121332964",  # Physics
            "C86803240",   # Biology
            "C185592680",  # Chemistry
        ]
        concept = random.choice(concept_ids)
        use_latest = random.random() < 0.65
        sort_mode = "publication_date:desc" if use_latest else "cited_by_count:desc"
        page    = random.randint(1, 5) if use_latest else random.randint(1, 50)
        self._log("Fetching", f"OpenAlex {'latest' if use_latest else 'top'} papers ({concept})")

        try:
            res = await client.get(
                "https://api.openalex.org/works",
                params={
                    "filter":   f"concepts.id:{concept},is_oa:true",
                    "sort":     sort_mode,
                    "per-page": 10,
                    "page":     page,
                    "mailto":   "webnet@localhost",
                },
            )
            res.raise_for_status()
            items = res.json().get("results", [])
            results: list[WebDocument] = []
            random.shuffle(items)
            for item in items[:5]:
                title = item.get("title") or ""
                doi   = item.get("doi") or ""
                url   = doi if doi else f"https://openalex.org/{item.get('id','')}"
                pub_date = str(item.get("publication_date") or "")[:10]
                oa_info = item.get("open_access") or {}
                lic_name = str((item.get("primary_location") or {}).get("license") or oa_info.get("oa_status") or "")
                # Reconstruct abstract from inverted index
                inv_abs = item.get("abstract_inverted_index") or {}
                if inv_abs:
                    word_pos: list[tuple[int, str]] = []
                    for word, positions in inv_abs.items():
                        for p in positions:
                            word_pos.append((p, word))
                    word_pos.sort()
                    abstract = " ".join(w for _, w in word_pos)
                else:
                    abstract = ""

                if not abstract:
                    continue

                concepts  = [c.get("display_name", "") for c in (item.get("concepts") or [])[:5]]
                authors_l = (item.get("authorships") or [])[:4]
                authors   = [
                    a.get("author", {}).get("display_name", "")
                    for a in authors_l
                ]
                body = (
                    f"Title: {title}\n"
                    f"Authors: {', '.join(filter(None, authors))}\n"
                    f"Concepts: {', '.join(filter(None, concepts))}\n\n"
                    f"Abstract:\n{abstract}"
                )
                doc = self._ingest(url, title, "openalex", body, published_at=pub_date, license_name=lic_name)
                if doc:
                    results.append(doc)
            return results
        except Exception as exc:
            self._log("Error", f"OpenAlex: {exc}", ok=False)
            return []

    # ------------------------------------------------------------------
    # Source 7: GitHub ML/AI/Systems Real Source Code + README files
    # ------------------------------------------------------------------

    async def _fetch_github(self, client: httpx.AsyncClient) -> list[WebDocument]:
        if not self._github_pool:
            self._github_pool = list(ML_REPOS)
            random.shuffle(self._github_pool)

        repo = ""
        for _ in range(min(8, len(self._github_pool))):
            cand = self._github_pool.pop()
            if (
                f"https://raw.githubusercontent.com/{cand}/main/README.md" not in self.corpus.visited_urls
                and f"https://raw.githubusercontent.com/{cand}/master/README.md" not in self.corpus.visited_urls
            ):
                repo = cand
                break

        if not repo:
            try:
                q_topic = random.choice(["python", "rust", "systems", "machine-learning", "database", "compiler"])
                sr = await client.get(
                    "https://api.github.com/search/repositories",
                    params={"q": f"topic:{q_topic} stars:>2000", "sort": "stars", "per_page": 25,
                            "page": random.randint(1, 4)},
                    timeout=10,
                )
                if sr.status_code == 200:
                    names = [item.get("full_name", "") for item in sr.json().get("items", []) if item.get("full_name")]
                    random.shuffle(names)
                    for nm in names:
                        if f"https://raw.githubusercontent.com/{nm}/main/README.md" not in self.corpus.visited_urls:
                            repo = nm
                            break
            except Exception:
                pass
        if not repo:
            repo = random.choice(ML_REPOS)

        results: list[WebDocument] = []
        raw_url = f"https://raw.githubusercontent.com/{repo}/main/README.md"
        self._log("Fetching", f"GitHub code & docs: {repo}", raw_url)

        # 1. Discover real source files (.py/.ts/.js/.rs/.go/.sql) via GitHub Trees API
        code_exts = (".py", ".ts", ".js", ".rs", ".go", ".sql")
        skip_parts = ("test", "vendor", "node_modules", "dist", "build", ".min.", "__pycache__", "docs/")
        active_branch = "main"
        candidate_paths: list[str] = []
        for br in ("main", "master"):
            try:
                tr = await client.get(
                    f"https://api.github.com/repos/{repo}/git/trees/{br}",
                    params={"recursive": "1"},
                    timeout=10,
                )
                if tr.status_code == 200:
                    active_branch = br
                    tree = tr.json().get("tree") or []
                    for entry in tree:
                        if entry.get("type") != "blob":
                            continue
                        p = str(entry.get("path") or "")
                        sz = int(entry.get("size") or 0)
                        low = p.lower()
                        if not low.endswith(code_exts) or sz < 500 or sz > 18000:
                            continue
                        if any(sp in low for sp in skip_parts):
                            continue
                        candidate_paths.append(p)
                    if candidate_paths:
                        break
            except Exception:
                continue

        if candidate_paths:
            random.shuffle(candidate_paths)
            for rel_path in candidate_paths[:6]:
                if len(results) >= 2:
                    break
                furl = f"https://raw.githubusercontent.com/{repo}/{active_branch}/{rel_path}"
                if furl in self.corpus.visited_urls or not _is_safe(furl):
                    continue
                try:
                    fr = await client.get(furl, timeout=10)
                    if fr.status_code == 200 and len(fr.text) >= 350:
                        wrapped = f"File: {repo}/{rel_path}\nSource: GitHub ({active_branch})\n\n{fr.text[:13500]}"
                        doc = self._ingest(furl, f"Code: {repo}/{rel_path}", "github", wrapped)
                        if doc:
                            results.append(doc)
                except Exception:
                    continue

        # 2. Also fetch README.md if not already visited
        for branch in (active_branch, "main", "master"):
            url = f"https://raw.githubusercontent.com/{repo}/{branch}/README.md"
            if url in self.corpus.visited_urls:
                continue
            try:
                r = await client.get(url, timeout=12)
                if r.status_code == 200 and len(r.text) > 400:
                    text = re.sub(r"\[!\[.*?\]\(.*?\)\]\(.*?\)", "", r.text)
                    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
                    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
                    text = re.sub(r"<.*?>", " ", text)
                    doc = self._ingest(url, f"README: {repo}", "github", text)
                    if doc:
                        results.append(doc)
                        break
            except Exception:
                pass
        return results

    # ------------------------------------------------------------------
    # Source 8: News RSS (BBC Technology + Science, NYT Tech)
    # ------------------------------------------------------------------

    async def _fetch_news(self, client: httpx.AsyncClient) -> list[WebDocument]:
        feed_url = random.choice(NEWS_RSS)
        self._log("Fetching", f"News RSS: {feed_url}")
        try:
            res = await client.get(feed_url, timeout=10)
            res.raise_for_status()
            root  = ET.fromstring(res.text)
            items = root.findall(".//item")
            # Keep newest items first (RSS feeds are ordered newest-first)
            results: list[WebDocument] = []
            for item in items[:8]:
                link_el = item.find("link")
                title_el= item.find("title")
                desc_el = item.find("description")
                pub_el  = item.find("pubDate")
                if link_el is None or title_el is None:
                    continue
                link  = (link_el.text or "").strip()
                title = (title_el.text or "").strip()
                desc  = _strip_html(desc_el.text or "") if desc_el is not None else ""
                pub_date = (pub_el.text or "").strip()[:32] if pub_el is not None else ""
                if not link or not _is_safe(link) or link in self.corpus.visited_urls:
                    continue
                # Respect robots.txt and domain rate limit before fetching full article HTML
                body = desc
                try:
                    allowed, _, wait_sec = await self.robots.check_allowed(client, link)
                    if allowed and wait_sec == 0.0:
                        doc = await self.robots.fetch_url(client, link, source="news", depth=0, allow_short_wait=False)
                        if doc:
                            results.append(doc)
                            if len(results) >= 2:
                                break
                            continue
                except Exception:
                    body = desc
                if len(body) >= 300:
                    full_text = f"{title}\n\n{body}"
                    doc = self._ingest(link, title, "news", full_text, published_at=pub_date)
                    if doc:
                        results.append(doc)
                if len(results) >= 2:
                    break
            return results
        except Exception as exc:
            self._log("Error", f"News RSS: {exc}", ok=False)
            return []

    # ------------------------------------------------------------------
    # Generic HTML fetcher (robots.txt enforced, for user-submitted URLs)
    # ------------------------------------------------------------------

    async def _fetch_html(
        self, client: httpx.AsyncClient, url: str, source: str = "web"
    ) -> WebDocument | None:
        return await self.robots.fetch_url(
            client, url, source=source, depth=0, allow_short_wait=True
        )
