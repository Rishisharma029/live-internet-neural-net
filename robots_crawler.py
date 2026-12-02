"""
robots_crawler.py — RFC 9309 robots.txt-compliant open-internet live crawler.

Pipeline & Safeguards:
  - Seed URLs & public XML sitemaps (discovered via robots.txt Sitemap: + live seeds)
  - Full RFC 9309 robots.txt enforcement per origin (cached 1h TTL, safe 401/403/5xx defaults)
  - Clear crawler User-Agent identity (WebNetBot/2.0)
  - Per-domain rate limiting (default 12s between requests; honors stricter Crawl-delay / Request-rate)
  - Automatic domain pause/backoff on HTTP 429 (honors Retry-After) or repeated 403 errors
  - Bounded page sizes (1.5 MB max), crawl depth (max 2), and total pages per run (500)
  - Bounded streaming HTML fetch, publication-date extraction, and clean article parsing
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
import email.utils
import gzip
import ipaddress
import random
import re
import time
from urllib.parse import urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser
import xml.etree.ElementTree as ET

import httpx

BOT_NAME = "WebNetBot"
USER_AGENT = (
    "WebNetBot/2.0 "
    "(+https://github.com/Rishisharma029/live-internet-neural-net; "
    "research/educational-neural-trainer)"
)

# Explicit crawl safeguards
DEFAULT_DOMAIN_DELAY_SEC = 12.0     # Low baseline request rate: 1 req / 12s per domain (10-15s range)
MAX_CRAWL_DELAY_SEC      = 90.0     # Skip domains requiring excessive crawl delays (> 90s)
MAX_PAGE_BYTES           = 1_500_000  # 1.5 MB max HTML/text download per page
MAX_ROBOTS_BYTES         = 262_144    # 256 KB max robots.txt
MAX_SITEMAP_BYTES        = 2_500_000  # 2.5 MB max sitemap XML
MAX_CRAWL_DEPTH          = 2          # 0 = seed/sitemap, 1 = outbound link, 2 = max depth
MAX_PAGES_PER_RUN        = 500        # Total open-web pages cap per crawl run

ROBOTS_CACHE_TTL_SEC     = 3600.0
HTTP_429_BASE_BACKOFF    = 180.0      # Pause domain >= 3 min on HTTP 429
HTTP_403_STREAK_PAUSE    = 2          # Pause domain after 2 consecutive 403s
HTTP_403_BACKOFF_SEC     = 900.0      # 15 min pause on repeated 403

SKIP_EXTENSIONS = (
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".7z", ".rar",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".bmp",
    ".mp3", ".mp4", ".webm", ".ogg", ".wav", ".avi", ".mov",
    ".css", ".js", ".mjs", ".woff", ".woff2", ".ttf", ".eot",
    ".exe", ".dmg", ".apk", ".iso", ".bin", ".xml", ".json",
)

SKIP_PATH_SUBSTRS = (
    "/login", "/signin", "/sign-in", "/signup", "/register", "/logout",
    "/cart", "/checkout", "/account", "/wp-admin", "/wp-login",
    "/cdn-cgi/", "/oauth", "/auth/",
)

# Public origins whose robots.txt exposes Sitemaps & live articles, plus tech/science hubs
PUBLIC_SEED_ORIGINS = [
    "https://news.mit.edu",
    "https://www.nasa.gov",
    "https://arstechnica.com",
    "https://www.bbc.com",
    "https://www.npr.org",
    "https://docs.python.org",
    "https://pytorch.org",
    "https://blog.cloudflare.com",
    "https://engineering.fb.com",
    "https://lwn.net",
    "https://dev.to",
    "https://phys.org",
    "https://www.sciencedaily.com",
    "https://simonwillison.net",
]

PUBLIC_SEED_URLS = [
    "https://news.mit.edu/topic/artificial-intelligence2",
    "https://www.nasa.gov/news/all-news/",
    "https://docs.python.org/3/whatsnew/index.html",
    "https://pytorch.org/blog/",
    "https://blog.cloudflare.com/",
    "https://lwn.net/",
    "https://simonwillison.net/",
]


def is_safe_public_url(url: str) -> bool:
    """Reject non-HTTP(S), localhost, private IPs, and unsupported binary URLs."""
    try:
        p = urlparse(url)
    except Exception:
        return False
    if p.scheme not in ("http", "https") or not p.netloc:
        return False
    host = (p.hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    except ValueError:
        pass
    path_low = (p.path or "").lower()
    if path_low.endswith(SKIP_EXTENSIONS):
        return False
    if any(tok in path_low for tok in SKIP_PATH_SUBSTRS):
        return False
    return True


def normalize_web_url(url: str) -> str:
    """Canonicalize URL by removing fragments and tracking params while preserving path/query."""
    try:
        p = urlparse(url.strip())
        scheme = p.scheme.lower()
        netloc = p.netloc.lower()
        path = p.path or "/"
        if len(path) > 1 and path.endswith("/"):
            path = path.rstrip("/")
        # Strip common utm/tracking query params
        query = p.query
        if query:
            kept = [
                kv for kv in query.split("&")
                if kv and not kv.lower().startswith(("utm_", "fbclid=", "gclid=", "ref="))
            ]
            query = "&".join(kept)
        return urlunparse((scheme, netloc, path, "", query, ""))
    except Exception:
        return url.strip()


def _parse_retry_after(raw: str | None) -> float | None:
    if not raw:
        return None
    raw = raw.strip()
    if raw.isdigit():
        return max(10.0, float(raw))
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        delta = dt.timestamp() - time.time()
        return max(10.0, delta)
    except Exception:
        return None


def _parse_robots_extras(lines: list[str]) -> tuple[list[str], float | None]:
    """Extract Sitemap directives and strictest applicable Crawl-delay / Request-rate."""
    sitemaps: list[str] = []
    seen_sm: set[str] = set()
    active_group = False
    matched_group = False
    bot_delays: list[float] = []
    star_delays: list[float] = []
    cur_agents: list[str] = []

    for raw_line in lines:
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            cur_agents = []
            active_group = False
            matched_group = False
            continue
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        k = key.strip().lower()
        v = val.strip()
        if k == "sitemap":
            if v.startswith(("http://", "https://")) and v not in seen_sm:
                seen_sm.add(v)
                sitemaps.append(v)
        elif k == "user-agent":
            ua = v.lower()
            cur_agents.append(ua)
            if ua == BOT_NAME.lower():
                matched_group = True
            elif ua == "*":
                active_group = True
        elif k == "crawl-delay":
            try:
                delay = float(v)
                if matched_group:
                    bot_delays.append(delay)
                elif active_group:
                    star_delays.append(delay)
            except ValueError:
                pass
        elif k == "request-rate":
            # Format: e.g. "1/15" or "1/15s"
            m = re.match(r"^\s*(\d+)\s*/\s*(\d+)", v)
            if m:
                reqs = max(1, int(m.group(1)))
                secs = max(1, int(m.group(2)))
                delay = secs / float(reqs)
                if matched_group:
                    bot_delays.append(delay)
                elif active_group:
                    star_delays.append(delay)

    effective = max(bot_delays) if bot_delays else (max(star_delays) if star_delays else None)
    return sitemaps, effective


@dataclass
class RobotsEntry:
    origin: str
    fetched_at: float
    status: int
    allow_all: bool
    disallow_all: bool
    parser: RobotFileParser | None = None
    sitemaps: list[str] = field(default_factory=list)
    crawl_delay: float | None = None


@dataclass
class DomainState:
    domain: str
    last_request_at: float = 0.0
    next_allowed_at: float = 0.0
    backoff_sec: float = HTTP_429_BASE_BACKOFF
    http_429_count: int = 0
    http_403_streak: int = 0
    paused_until: float = 0.0
    pause_reason: str = ""
    pages_fetched: int = 0
    crawl_delay: float = DEFAULT_DOMAIN_DELAY_SEC


async def _read_bounded_bytes(
    client: httpx.AsyncClient, url: str, max_bytes: int, timeout: float = 12.0
) -> tuple[int, dict[str, str], bytes] | None:
    """Stream an HTTP GET response and abort immediately if size exceeds max_bytes."""
    async with client.stream("GET", url, timeout=timeout) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        cl = headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > max_bytes:
            return resp.status_code, headers, b""
        buf = bytearray()
        async for chunk in resp.aiter_bytes(chunk_size=16_384):
            buf.extend(chunk)
            if len(buf) > max_bytes:
                return resp.status_code, headers, b""
        return resp.status_code, headers, bytes(buf)


def extract_clean_article(url: str, html_text: str) -> tuple[str, str, list[str]]:
    """Extract clean article title, readable prose (+ date metadata), and outbound links."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html_text, "html.parser")
    pub_date = ""
    for meta_sel in (
        {"property": "article:published_time"},
        {"name": "pubdate"},
        {"name": "publishdate"},
        {"name": "date"},
        {"property": "og:updated_time"},
    ):
        tag = soup.find("meta", attrs=meta_sel)
        if tag and tag.get("content"):
            pub_date = str(tag["content"]).strip()[:32]
            break
    if not pub_date:
        t_tag = soup.find("time", attrs={"datetime": True})
        if t_tag:
            pub_date = str(t_tag.get("datetime", "")).strip()[:32]

    # Collect outbound links BEFORE decomposing nav/body wrappers (skip obvious footer/nav chrome)
    raw_links: list[str] = []
    main_scope = soup.find("article") or soup.find("main") or soup.body or soup
    for a in main_scope.find_all("a", href=True):
        href = (a.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        joined = urljoin(url, href).split("#")[0]
        if is_safe_public_url(joined):
            raw_links.append(joined)

    # Strip non-content boilerplate tags
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "aside", "header", "form", "iframe"]):
        tag.decompose()

    title = ""
    og_t = soup.find("meta", attrs={"property": "og:title"})
    if og_t and og_t.get("content"):
        title = str(og_t["content"]).strip()
    if not title and soup.title and soup.title.string:
        title = soup.title.string.strip()
    if not title:
        h1 = soup.find("h1")
        if h1:
            title = h1.get_text(" ", strip=True)
    title = re.sub(r"\s+", " ", title).strip()[:160] or urlparse(url).netloc

    container = soup.find("article") or soup.find("main") or soup
    blocks = [
        el.get_text(" ", strip=True)
        for el in container.find_all(["h1", "h2", "h3", "p", "li", "pre"])
    ]
    body = "\n".join(b for b in blocks if len(b) >= 28)
    if len(body) < 350 and container is not soup:
        blocks = [
            el.get_text(" ", strip=True)
            for el in soup.find_all(["h1", "h2", "h3", "p", "li"])
        ]
        body = "\n".join(b for b in blocks if len(b) >= 28)
    if len(body) < 300:
        body = soup.get_text("\n", strip=True)

    header_lines = [f"Title: {title}", f"Source URL: {url}"]
    if pub_date:
        header_lines.append(f"Published: {pub_date}")
    full_text = "\n".join(header_lines) + "\n\n" + body
    return title, full_text, raw_links


class RobotsWebCrawler:
    """
    RFC 9309 robots.txt-enforced open-web crawler with sitemap discovery,
    per-domain rate limiting, 429/403 backoff pausing, and bounded frontier depth/size.
    """

    def __init__(
        self,
        log_fn,
        ingest_fn,
        is_visited_fn,
        domain_delay_sec: float = DEFAULT_DOMAIN_DELAY_SEC,
        max_page_bytes: int = MAX_PAGE_BYTES,
        max_depth: int = MAX_CRAWL_DEPTH,
        max_pages_per_run: int = MAX_PAGES_PER_RUN,
    ) -> None:
        self._log = log_fn
        self._ingest = ingest_fn
        self._is_visited = is_visited_fn

        self.domain_delay_sec = float(domain_delay_sec)
        self.max_page_bytes = int(max_page_bytes)
        self.max_depth = int(max_depth)
        self.max_pages_per_run = int(max_pages_per_run)

        self.robots_cache: dict[str, RobotsEntry] = {}
        self.domain_states: dict[str, DomainState] = {}
        self.frontier: deque[tuple[str, int, str]] = deque(maxlen=600)  # (url, depth, origin_tag)
        self._frontier_seen: set[str] = set()
        self._pending_sitemaps: deque[str] = deque(maxlen=120)
        self._parsed_sitemaps: set[str] = set()
        self._seed_idx = 0
        self._hn_ids_seen: set[int] = set()
        self._last_discovery_at = 0.0
        self._global_429_streak = 0
        self._global_pause_until = 0.0

        # Telemetry metrics
        self.pages_in_run = 0
        self.robots_allowed = 0
        self.robots_blocked = 0
        self.sitemaps_parsed = 0
        self.rate_waits = 0
        self.rejected_oversize = 0
        self.errors_429 = 0
        self.errors_403 = 0

    def reset_run(self) -> None:
        """Start a fresh run quota while preserving robots.txt cache and domain cooldowns."""
        self.pages_in_run = 0
        self._log("Run Reset", f"Crawl run counter reset (limit {self.max_pages_per_run} pages)")

    def _domain_state(self, domain: str) -> DomainState:
        d = domain.lower()
        st = self.domain_states.get(d)
        if st is None:
            st = DomainState(domain=d, crawl_delay=self.domain_delay_sec)
            self.domain_states[d] = st
        return st

    def enqueue_url(self, url: str, depth: int = 0, tag: str = "web", front: bool = False) -> bool:
        if depth > self.max_depth:
            return False
        if not is_safe_public_url(url):
            return False
        norm = normalize_web_url(url)
        if self._is_visited(url) or self._is_visited(norm) or norm in self._frontier_seen:
            return False
        self._frontier_seen.add(norm)
        if len(self._frontier_seen) > 4000:
            self._frontier_seen.clear()
        item = (url, depth, tag)
        if front:
            self.frontier.appendleft(item)
        else:
            self.frontier.append(item)
        return True

    def _record_domain_request(self, domain: str, delay_sec: float | None = None) -> None:
        now = time.time()
        st = self._domain_state(domain)
        eff = max(self.domain_delay_sec, delay_sec if delay_sec is not None else st.crawl_delay)
        st.crawl_delay = eff
        st.last_request_at = now
        st.next_allowed_at = now + eff

    def _handle_http_status(self, domain: str, status: int, retry_after: str | None = None) -> None:
        now = time.time()
        st = self._domain_state(domain)
        if status == 429:
            self.errors_429 += 1
            self._global_429_streak += 1
            st.http_429_count += 1
            wait = _parse_retry_after(retry_after) or st.backoff_sec
            wait = max(HTTP_429_BASE_BACKOFF, min(1800.0, wait))
            st.paused_until = now + wait
            st.pause_reason = f"HTTP 429 ({int(wait)}s)"
            st.backoff_sec = min(1800.0, st.backoff_sec * 2.0)
            self._log("429 Paused", f"HTTP 429 on {domain} — pausing domain for {int(wait)}s", ok=False)
            if self._global_429_streak >= 3:
                self._global_pause_until = now + 120.0
                self._log("Backoff", "Multiple 429 responses — global web crawl paused 120s", ok=False)
        elif status == 403:
            self.errors_403 += 1
            st.http_403_streak += 1
            if st.http_403_streak >= HTTP_403_STREAK_PAUSE:
                st.paused_until = now + HTTP_403_BACKOFF_SEC
                st.pause_reason = f"Repeated 403 ({st.http_403_streak}x)"
                self._log(
                    "403 Paused",
                    f"Repeated HTTP 403 on {domain} — paused for {int(HTTP_403_BACKOFF_SEC)}s",
                    ok=False,
                )
        elif 200 <= status < 300:
            self._global_429_streak = 0
            st.http_403_streak = 0
            st.backoff_sec = HTTP_429_BASE_BACKOFF
            st.pages_fetched += 1

    async def get_robots(self, client: httpx.AsyncClient, url: str) -> RobotsEntry:
        """Fetch & parse /robots.txt for the URL's origin, enforcing RFC 9309 rules."""
        p = urlparse(url)
        origin = f"{p.scheme.lower()}://{p.netloc.lower()}"
        domain = p.netloc.lower()
        now = time.time()

        cached = self.robots_cache.get(origin)
        if cached and (now - cached.fetched_at) < ROBOTS_CACHE_TTL_SEC:
            return cached

        robots_url = f"{origin}/robots.txt"
        st = self._domain_state(domain)
        try:
            res_tuple = await _read_bounded_bytes(client, robots_url, MAX_ROBOTS_BYTES, timeout=8.0)
            self._record_domain_request(domain)
            if res_tuple is None:
                entry = RobotsEntry(origin=origin, fetched_at=now, status=0, allow_all=False, disallow_all=True)
                self.robots_cache[origin] = entry
                return entry
            status, headers, raw = res_tuple
        except Exception as exc:
            st.paused_until = now + 60.0
            st.pause_reason = f"robots.txt error: {str(exc)[:40]}"
            entry = RobotsEntry(origin=origin, fetched_at=now, status=0, allow_all=False, disallow_all=True)
            self.robots_cache[origin] = entry
            return entry

        if status in (429, 403):
            self._handle_http_status(domain, status, headers.get("retry-after"))
            entry = RobotsEntry(origin=origin, fetched_at=now, status=status, allow_all=False, disallow_all=True)
            self.robots_cache[origin] = entry
            return entry

        if status in (401, 500, 502, 503, 504):
            st.paused_until = now + 120.0
            st.pause_reason = f"robots HTTP {status}"
            entry = RobotsEntry(origin=origin, fetched_at=now, status=status, allow_all=False, disallow_all=True)
            self.robots_cache[origin] = entry
            return entry

        if status in (404, 410):
            # Per RFC 9309: missing robots.txt means full crawl allowed (default delay still enforced)
            entry = RobotsEntry(origin=origin, fetched_at=now, status=status, allow_all=True, disallow_all=False)
            self.robots_cache[origin] = entry
            return entry

        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        rp = RobotFileParser()
        rp.set_url(robots_url)
        rp.parse(lines)

        sitemaps, delay = _parse_robots_extras(lines)
        if not sitemaps:
            try:
                sitemaps = list(rp.site_maps() or [])
            except Exception:
                sitemaps = []

        if delay is not None:
            st.crawl_delay = max(self.domain_delay_sec, delay)
            if delay > MAX_CRAWL_DELAY_SEC:
                st.paused_until = now + 600.0
                st.pause_reason = f"Crawl-delay {int(delay)}s > cap"

        entry = RobotsEntry(
            origin=origin,
            fetched_at=now,
            status=status,
            allow_all=False,
            disallow_all=False,
            parser=rp,
            sitemaps=sitemaps[:8],
            crawl_delay=delay,
        )
        self.robots_cache[origin] = entry
        if sitemaps:
            preferred = sorted(
                sitemaps,
                key=lambda s: (
                    0 if any(w in s.lower() for w in ("news", "latest", "recent", "post", "blog", "article")) else 1,
                    len(s),
                ),
            )
            for sm in preferred[:3]:
                if sm not in self._parsed_sitemaps and sm not in self._pending_sitemaps:
                    self._pending_sitemaps.append(sm)
            self._log("robots.txt", f"{domain}: {len(sitemaps)} sitemap(s), delay={st.crawl_delay:.0f}s", robots_url)
        return entry

    async def check_allowed(self, client: httpx.AsyncClient, url: str) -> tuple[bool, str, float]:
        """Verify robots.txt permission, domain pause state, and rate limit."""
        if not is_safe_public_url(url):
            return False, "unsafe-url", 0.0
        p = urlparse(url)
        domain = p.netloc.lower()
        now = time.time()

        if now < self._global_pause_until:
            return False, "global-429-pause", self._global_pause_until - now

        st = self._domain_state(domain)
        if now < st.paused_until:
            return False, st.pause_reason or "domain-paused", st.paused_until - now

        entry = await self.get_robots(client, url)
        # Re-check pause in case fetching robots.txt hit 429/403 or extreme Crawl-delay
        now = time.time()
        if now < st.paused_until:
            return False, st.pause_reason or "domain-paused", st.paused_until - now

        if entry.disallow_all:
            self.robots_blocked += 1
            return False, f"robots-disallow (HTTP {entry.status})", 0.0

        allowed = True
        if not entry.allow_all and entry.parser is not None:
            allowed = entry.parser.can_fetch(USER_AGENT, url) and entry.parser.can_fetch(BOT_NAME, url)

        if not allowed:
            self.robots_blocked += 1
            return False, "robots.txt Disallow", 0.0

        self.robots_allowed += 1
        wait_needed = max(0.0, st.next_allowed_at - time.time())
        return True, "ok", wait_needed

    async def parse_sitemap(self, client: httpx.AsyncClient, sitemap_url: str, depth: int = 0) -> int:
        """Fetch an XML (or .xml.gz) sitemap referenced by robots.txt and enqueue newest URLs."""
        if depth > 1 or sitemap_url in self._parsed_sitemaps:
            return 0
        # Bypass SKIP_EXTENSIONS .xml guard specifically when checking robots permission for sitemap
        p = urlparse(sitemap_url)
        if p.scheme not in ("http", "https") or not p.netloc:
            return 0
        domain = p.netloc.lower()
        now = time.time()
        st = self._domain_state(domain)
        if now < st.paused_until or now < st.next_allowed_at:
            return 0

        entry = await self.get_robots(client, sitemap_url)
        if entry.disallow_all:
            return 0
        if entry.parser is not None and not entry.parser.can_fetch(USER_AGENT, sitemap_url):
            return 0

        self._parsed_sitemaps.add(sitemap_url)
        if len(self._parsed_sitemaps) > 400:
            self._parsed_sitemaps.clear()

        try:
            res = await _read_bounded_bytes(client, sitemap_url, MAX_SITEMAP_BYTES, timeout=12.0)
            self._record_domain_request(domain)
            if res is None:
                return 0
            status, headers, raw = res
            self._handle_http_status(domain, status, headers.get("retry-after"))
            if status >= 400 or not raw:
                return 0

            if sitemap_url.endswith(".gz") or headers.get("content-encoding", "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                try:
                    raw = gzip.decompress(raw)[:MAX_SITEMAP_BYTES]
                except Exception:
                    pass
            xml_text = raw.decode("utf-8", errors="replace")
            root = ET.fromstring(xml_text)
        except Exception:
            return 0

        self.sitemaps_parsed += 1
        tag_name = root.tag.lower().split("}")[-1]

        if tag_name == "sitemapindex":
            children: list[tuple[str, str]] = []
            for sm in root:
                if sm.tag.lower().endswith("sitemap"):
                    loc = ""
                    lastmod = ""
                    for ch in sm:
                        t = ch.tag.lower().split("}")[-1]
                        if t == "loc" and ch.text:
                            loc = ch.text.strip()
                        elif t == "lastmod" and ch.text:
                            lastmod = ch.text.strip()
                    if loc:
                        # Prefer news / recent / post / blog sitemaps
                        score = (lastmod or "") + ("~news" if "news" in loc.lower() or "post" in loc.lower() else "")
                        children.append((score, loc))
            children.sort(reverse=True)
            added = 0
            for _, child_url in children[:2]:
                added += await self.parse_sitemap(client, child_url, depth=depth + 1)
                if added >= 25:
                    break
            return added

        # Standard <urlset>: sort by <lastmod> descending so WebNet ingests the LATEST articles
        urls: list[tuple[str, str]] = []
        for url_el in root:
            if url_el.tag.lower().endswith("url"):
                loc = ""
                lastmod = ""
                for ch in url_el:
                    t = ch.tag.lower().split("}")[-1]
                    if t == "loc" and ch.text:
                        loc = ch.text.strip()
                    elif t == "lastmod" and ch.text:
                        lastmod = ch.text.strip()
                if loc and is_safe_public_url(loc):
                    urls.append((lastmod, loc))
        urls.sort(key=lambda x: x[0], reverse=True)
        added = 0
        for _, u in urls[:30]:
            if self.enqueue_url(u, depth=0, tag="sitemap"):
                added += 1
        if added:
            self._log("Sitemap", f"{domain}: queued {added} latest URL(s)", sitemap_url)
        return added

    async def discover_live_urls(self, client: httpx.AsyncClient) -> int:
        """Discover latest real-world URLs from robots.txt Sitemaps, seed hubs, and Hacker News."""
        now = time.time()
        self._last_discovery_at = now
        queued = 0

        # 1. Seed a couple of seed URLs directly on cold start
        if self.pages_in_run == 0 and not self.frontier:
            seeds = list(PUBLIC_SEED_URLS)
            random.shuffle(seeds)
            for su in seeds[:4]:
                if self.enqueue_url(su, depth=0, tag="seed"):
                    queued += 1

        # 2. Drain any pending sitemaps whose domain rate-limit window is ready
        ready_sms: list[str] = []
        keep_sms: list[str] = []
        while self._pending_sitemaps:
            sm_url = self._pending_sitemaps.popleft()
            sm_dom = urlparse(sm_url).netloc.lower()
            sm_st = self._domain_state(sm_dom)
            if len(ready_sms) < 2 and now >= sm_st.paused_until and now >= sm_st.next_allowed_at:
                ready_sms.append(sm_url)
            else:
                keep_sms.append(sm_url)
        self._pending_sitemaps.extend(keep_sms)
        for sm_url in ready_sms:
            queued += await self.parse_sitemap(client, sm_url)
            if queued >= 15:
                break

        # 3. Probe next seed origin's /robots.txt to discover its sitemaps & rules
        origin = PUBLIC_SEED_ORIGINS[self._seed_idx % len(PUBLIC_SEED_ORIGINS)]
        self._seed_idx += 1
        entry = await self.get_robots(client, origin + "/")
        if not entry.sitemaps and not entry.disallow_all:
            if self.enqueue_url(origin + "/", depth=0, tag="seed"):
                queued += 1

        # 4. Real-time breaking web articles via Hacker News Top/New Stories
        try:
            endpoint = random.choice([
                "https://hacker-news.firebaseio.com/v0/topstories.json",
                "https://hacker-news.firebaseio.com/v0/newstories.json",
            ])
            r = await client.get(endpoint, timeout=8.0)
            if r.status_code == 200:
                ids = [int(i) for i in (r.json() or [])[:35] if int(i) not in self._hn_ids_seen]
                random.shuffle(ids)
                for sid in ids[:5]:
                    self._hn_ids_seen.add(sid)
                    ir = await client.get(f"https://hacker-news.firebaseio.com/v0/item/{sid}.json", timeout=6.0)
                    if ir.status_code == 200:
                        item = ir.json() or {}
                        u = item.get("url") or ""
                        if u and is_safe_public_url(u):
                            if self.enqueue_url(u, depth=0, tag="hn-live"):
                                queued += 1
                if len(self._hn_ids_seen) > 1000:
                    self._hn_ids_seen.clear()
        except Exception:
            pass

        return queued

    def _pop_ready_frontier_url(self) -> tuple[str, int, str] | None:
        """Pick earliest ready frontier URL, preferring origins with cached robots.txt."""
        if not self.frontier:
            return None
        now = time.time()
        if now < self._global_pause_until:
            return None
        fallback_idx: int | None = None
        for idx, (url, _depth, _tag) in enumerate(self.frontier):
            p = urlparse(url)
            origin = f"{p.scheme.lower()}://{p.netloc.lower()}"
            domain = p.netloc.lower()
            st = self._domain_state(domain)
            if now >= st.paused_until and now >= st.next_allowed_at:
                if origin in self.robots_cache:
                    item = self.frontier[idx]
                    del self.frontier[idx]
                    return item
                if fallback_idx is None:
                    fallback_idx = idx
        if fallback_idx is not None:
            item = self.frontier[fallback_idx]
            del self.frontier[fallback_idx]
            return item
        return None

    async def fetch_url(
        self,
        client: httpx.AsyncClient,
        url: str,
        source: str = "web",
        depth: int = 0,
        allow_short_wait: bool = True,
    ):
        """Fetch a single URL safely with full robots.txt, rate-limit, size, and 429/403 safeguards."""
        norm = normalize_web_url(url)
        if self._is_visited(url) or self._is_visited(norm):
            return None
        if depth > self.max_depth:
            return None

        allowed, reason, wait_sec = await self.check_allowed(client, url)
        domain = urlparse(url).netloc.lower()
        if not allowed:
            if reason == "robots.txt Disallow":
                self._log("Robots Skip", f"Disallowed by {domain}/robots.txt", url, ok=True)
            else:
                self._log("Deferred", f"{domain}: {reason}", url, ok=True)
            return None

        if wait_sec > 0:
            if allow_short_wait and wait_sec <= 15.0:
                self.rate_waits += 1
                self._log("Rate Wait", f"Waiting {wait_sec:.1f}s for {domain} crawl-delay", url)
                await asyncio.sleep(wait_sec)
            else:
                # Requeue without blocking the whole pipeline
                self.enqueue_url(url, depth=depth, tag=source, front=False)
                return None

        self._log("Crawling", f"[d={depth}] {url[:75]}", url=url)
        try:
            res = await _read_bounded_bytes(client, url, self.max_page_bytes, timeout=12.0)
            self._record_domain_request(domain)
            if res is None:
                return None
            status, headers, raw = res
            self._handle_http_status(domain, status, headers.get("retry-after"))

            if status in (429, 403) or status >= 400:
                return None
            if not raw:
                self.rejected_oversize += 1
                self._log("Skipped", f"Exceeded {self.max_page_bytes // 1000} KB cap: {domain}", url, ok=True)
                return None

            ctype = headers.get("content-type", "").lower()
            text_body = raw.decode("utf-8", errors="replace")

            if "text/plain" in ctype or "text/markdown" in ctype:
                if len(text_body.strip()) < 250:
                    return None
                self.pages_in_run += 1
                return self._ingest(url, domain, source, f"Title: {domain}\nSource URL: {url}\n\n{text_body}")

            if "text/html" not in ctype and "application/xhtml+xml" not in ctype:
                return None

            title, full_text, outbound = extract_clean_article(url, text_body)
            if (depth + 1) <= self.max_depth and outbound:
                random.shuffle(outbound)
                # Enqueue up to 6 diverse outbound links at depth + 1
                added_out = 0
                for nxt in outbound:
                    if added_out >= 6:
                        break
                    if self.enqueue_url(nxt, depth=depth + 1, tag="outbound"):
                        added_out += 1

            doc = self._ingest(url, title, source, full_text)
            if doc:
                self.pages_in_run += 1
            return doc
        except Exception as exc:
            self._log("Error", f"Web fetch {domain}: {str(exc)[:110]}", url=url, ok=False)
            return None

    async def fetch_next(self, client: httpx.AsyncClient):
        """Autonomous step: check run cap, discover latest sitemaps/links, and fetch one ready page."""
        if self.pages_in_run >= self.max_pages_per_run:
            self._log("Run Cap", f"Reached {self.pages_in_run}/{self.max_pages_per_run} web pages/run")
            return None

        now = time.time()
        if now < self._global_pause_until:
            return None

        if len(self.frontier) < 6 or (now - self._last_discovery_at) > 90.0:
            await self.discover_live_urls(client)

        ready = self._pop_ready_frontier_url()
        if not ready:
            await self.discover_live_urls(client)
            ready = self._pop_ready_frontier_url()
            if not ready:
                return None

        url, depth, _tag = ready
        # Wait politely if only its freshly fetched robots.txt put it on its first 12s delay
        doc = await self.fetch_url(client, url, source="web", depth=depth, allow_short_wait=True)
        return [doc] if doc else []

    def stats(self) -> dict:
        now = time.time()
        paused = [
            {
                "domain": d,
                "reason": st.pause_reason,
                "remaining_sec": max(0, int(st.paused_until - now)),
            }
            for d, st in self.domain_states.items()
            if st.paused_until > now
        ]
        return {
            "user_agent": BOT_NAME,
            "domain_delay_sec": self.domain_delay_sec,
            "max_depth": self.max_depth,
            "max_page_kb": self.max_page_bytes // 1000,
            "pages_in_run": self.pages_in_run,
            "max_pages_per_run": self.max_pages_per_run,
            "run_capped": self.pages_in_run >= self.max_pages_per_run,
            "robots_allowed": self.robots_allowed,
            "robots_blocked": self.robots_blocked,
            "sitemaps_parsed": self.sitemaps_parsed,
            "pending_sitemaps": len(self._pending_sitemaps),
            "frontier_size": len(self.frontier),
            "cached_robots": len(self.robots_cache),
            "rejected_oversize": self.rejected_oversize,
            "errors_429": self.errors_429,
            "errors_403": self.errors_403,
            "paused_domains": paused[:8],
        }
