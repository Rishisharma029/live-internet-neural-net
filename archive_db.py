"""
archive_db.py — Persistent SQLite + FTS5 Knowledge Archive & Hybrid Search/Digest.

Stores every deduplicated, quality-filtered document ingested by WebCorpus
(including local notes/code) across restarts, supports instant FTS5 BM25
search + TF-IDF reranking for RAG, and builds topic digests.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_STOPWORDS = set(
    "the and for that with this from are was were have has had not but you all can "
    "our out use any into more than when what which their there these those about also "
    "been such only over very well each most some could would should may will using used "
    "based paper model models data results method methods system approach learning neural "
    "between however while where after before first second study show shown high low large "
    "small number value function time work case way one two three new http https com org".split()
)


class KnowledgeArchive:
    """Thread-safe permanent SQLite FTS5 archive + TF-IDF retrieval."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT UNIQUE NOT NULL,
                    domain TEXT NOT NULL,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    text TEXT NOT NULL,
                    chars INTEGER NOT NULL,
                    quality REAL NOT NULL,
                    content_hash TEXT,
                    fetched_at REAL NOT NULL,
                    published_at TEXT NOT NULL DEFAULT '',
                    license TEXT NOT NULL DEFAULT ''
                );
                """
            )
            # Migrate existing schemas cleanly without losing archived documents
            cols = {r[1] for r in cur.execute("PRAGMA table_info(documents)").fetchall()}
            if "published_at" not in cols:
                cur.execute("ALTER TABLE documents ADD COLUMN published_at TEXT NOT NULL DEFAULT '';")
            if "license" not in cols:
                cur.execute("ALTER TABLE documents ADD COLUMN license TEXT NOT NULL DEFAULT '';")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS blocked_sources (
                    pattern TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    blocked_at REAL NOT NULL
                );
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_docs_source ON documents(source);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_docs_fetched ON documents(fetched_at DESC);")
            cur.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                    title, text, source UNINDEXED, url UNINDEXED,
                    content='documents', content_rowid='id'
                );
                """
            )
            # Keep FTS5 synchronized cleanly via triggers
            cur.execute(
                """
                CREATE TRIGGER IF NOT EXISTS docs_ai AFTER INSERT ON documents BEGIN
                    INSERT INTO docs_fts(rowid, title, text, source, url)
                    VALUES (new.id, new.title, new.text, new.source, new.url);
                END;
                """
            )
            cur.execute(
                """
                CREATE TRIGGER IF NOT EXISTS docs_ad AFTER DELETE ON documents BEGIN
                    INSERT INTO docs_fts(docs_fts, rowid, title, text, source, url)
                    VALUES ('delete', old.id, old.title, old.text, old.source, old.url);
                END;
                """
            )
            self._conn.commit()

    def is_blocked(self, url: str) -> bool:
        if not url:
            return False
        dom = urlparse(url).netloc.lower()
        with self._lock:
            cur = self._conn.cursor()
            row = cur.execute(
                "SELECT 1 FROM blocked_sources WHERE pattern = ? OR pattern = ? LIMIT 1",
                (url.strip(), dom),
            ).fetchone()
            return row is not None

    def list_blocked(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT pattern, kind, reason, blocked_at FROM blocked_sources ORDER BY blocked_at DESC LIMIT 200"
            ).fetchall()
        return [dict(r) for r in rows]

    def unblock_source(self, pattern: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM blocked_sources WHERE pattern = ?", (pattern.strip(),))
            self._conn.commit()
            return cur.rowcount > 0

    def remove_source(
        self,
        doc_id: int | None = None,
        url: str | None = None,
        domain: str | None = None,
        block_future: bool = True,
        reason: str = "removed by user",
    ) -> dict:
        removed_urls: list[str] = []
        blocked_pattern = ""
        with self._lock:
            cur = self._conn.cursor()
            if doc_id is not None and not url and not domain:
                row = cur.execute("SELECT url, domain FROM documents WHERE id = ?", (int(doc_id),)).fetchone()
                if row:
                    url = row["url"]
            if domain:
                dom = domain.lower().strip()
                rows = cur.execute("SELECT url FROM documents WHERE LOWER(domain) = ?", (dom,)).fetchall()
                removed_urls = [r["url"] for r in rows]
                cur.execute("DELETE FROM documents WHERE LOWER(domain) = ?", (dom,))
                deleted = cur.rowcount
                if block_future:
                    blocked_pattern = dom
                    cur.execute(
                        "INSERT OR REPLACE INTO blocked_sources (pattern, kind, reason, blocked_at) VALUES (?, 'domain', ?, ?)",
                        (dom, reason[:120], time.time()),
                    )
            elif url:
                u = url.strip()
                rows = cur.execute("SELECT url FROM documents WHERE url = ?", (u,)).fetchall()
                removed_urls = [r["url"] for r in rows] or [u]
                cur.execute("DELETE FROM documents WHERE url = ?", (u,))
                deleted = cur.rowcount
                if block_future:
                    blocked_pattern = u
                    cur.execute(
                        "INSERT OR REPLACE INTO blocked_sources (pattern, kind, reason, blocked_at) VALUES (?, 'url', ?, ?)",
                        (u, reason[:120], time.time()),
                    )
            elif doc_id is not None:
                cur.execute("DELETE FROM documents WHERE id = ?", (int(doc_id),))
                deleted = cur.rowcount
            else:
                return {"ok": False, "error": "Provide doc_id, url, or domain."}
            self._conn.commit()
        return {
            "ok": True,
            "deleted_count": int(deleted),
            "removed_urls": removed_urls,
            "blocked_pattern": blocked_pattern,
        }

    def upsert_document(
        self,
        url: str,
        domain: str,
        title: str,
        source: str,
        text: str,
        quality: float,
        content_hash: str,
        fetched_at: float,
        published_at: str = "",
        license_name: str = "",
    ) -> bool:
        dom = (domain or urlparse(url).netloc or source).lower()
        with self._lock:
            try:
                cur = self._conn.cursor()
                blk = cur.execute(
                    "SELECT 1 FROM blocked_sources WHERE pattern = ? OR pattern = ? LIMIT 1",
                    (url, dom),
                ).fetchone()
                if blk is not None:
                    return False
                cur.execute(
                    """
                    INSERT OR IGNORE INTO documents
                        (url, domain, title, source, text, chars, quality, content_hash, fetched_at, published_at, license)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        url, dom, title, source, text, len(text), float(quality),
                        content_hash, float(fetched_at), str(published_at or "")[:40],
                        str(license_name or "")[:80],
                    ),
                )
                inserted = cur.rowcount > 0
                self._conn.commit()
                return inserted
            except sqlite3.Error:
                return False

    def backfill_from_docs(self, docs) -> int:
        added = 0
        for d in docs:
            if self.upsert_document(
                url=d.url,
                domain=d.domain,
                title=d.title,
                source=d.source,
                text=d.text,
                quality=d.quality,
                content_hash=getattr(d, "content_hash", ""),
                fetched_at=d.fetched_at,
                published_at=getattr(d, "published_at", ""),
                license_name=getattr(d, "license_name", ""),
            ):
                added += 1
        return added

    def stats(self) -> dict:
        with self._lock:
            cur = self._conn.cursor()
            row = cur.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(chars), 0) AS c, COALESCE(AVG(quality), 0) AS q FROM documents"
            ).fetchone()
            by_src = cur.execute(
                "SELECT source, COUNT(*) AS n, COALESCE(SUM(chars), 0) AS c FROM documents GROUP BY source ORDER BY n DESC"
            ).fetchall()
        db_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "total_docs": int(row["n"]),
            "total_chars": int(row["c"]),
            "avg_quality": round(float(row["q"]), 3),
            "db_kb": round(db_bytes / 1024.0, 1),
            "by_source": [{"source": r["source"], "count": int(r["n"]), "chars": int(r["c"])} for r in by_src],
        }

    def sample_training_texts(self, limit: int = 32, source: str | None = None) -> list[dict]:
        with self._lock:
            cur = self._conn.cursor()
            if source:
                rows = cur.execute(
                    "SELECT id, url, title, source, text, quality FROM documents WHERE source = ? ORDER BY fetched_at DESC LIMIT ?",
                    (source, limit),
                ).fetchall()
            else:
                rows = cur.execute(
                    "SELECT id, url, title, source, text, quality FROM documents ORDER BY RANDOM() LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _best_passage(text: str, query_terms: list[str], max_chars: int = 420) -> str:
        if len(text) <= max_chars:
            return text
        if not query_terms:
            return text[:max_chars] + "..."
        best_pos = 0
        best_hits = -1
        step = 140
        low = text.lower()
        for start in range(0, max(1, len(text) - max_chars + 1), step):
            win = low[start : start + max_chars]
            hits = sum(win.count(t) for t in query_terms)
            if hits > best_hits:
                best_hits = hits
                best_pos = start
        snippet = text[best_pos : best_pos + max_chars].strip()
        if best_pos > 0:
            snippet = "..." + snippet
        if best_pos + max_chars < len(text):
            snippet = snippet + "..."
        return snippet

    def search(self, query: str, limit: int = 8, source: str | None = None, strict: bool = False) -> list[dict]:
        terms = [t for t in re.findall(r"[a-zA-Z0-9]{2,}", query.lower()) if len(t) >= 2]
        candidates: list[dict] = []
        with self._lock:
            cur = self._conn.cursor()
            if terms:
                fts_q = " OR ".join(f'"{t}"' for t in terms[:10])
                sql = (
                    "SELECT d.id, d.url, d.domain, d.title, d.source, d.text, d.chars, d.quality, "
                    "d.content_hash, d.fetched_at, d.published_at, d.license, bm25(docs_fts) AS rank "
                    "FROM docs_fts JOIN documents d ON docs_fts.rowid = d.id "
                    "WHERE docs_fts MATCH ? "
                )
                params: list = [fts_q]
                if source:
                    sql += "AND d.source = ? "
                    params.append(source)
                sql += "ORDER BY rank LIMIT ?"
                params.append(max(24, limit * 4))
                try:
                    candidates = [dict(r) for r in cur.execute(sql, params).fetchall()]
                except sqlite3.Error:
                    candidates = []
            if not candidates and not strict:
                sql = (
                    "SELECT id, url, domain, title, source, text, chars, quality, "
                    "content_hash, fetched_at, published_at, license FROM documents "
                )
                params = []
                if source:
                    sql += "WHERE source = ? "
                    params.append(source)
                sql += "ORDER BY fetched_at DESC LIMIT ?"
                params.append(max(24, limit * 4))
                candidates = [dict(r) for r in cur.execute(sql, params).fetchall()]

        if not candidates:
            return []

        # Hybrid TF-IDF cosine reranking on candidate pool
        scores = [0.0] * len(candidates)
        if query.strip():
            try:
                corpus_texts = [f"{c['title']} {c['text'][:2500]}" for c in candidates]
                vec = TfidfVectorizer(max_features=3000, stop_words="english", ngram_range=(1, 2))
                mat = vec.fit_transform(corpus_texts + [query])
                sims = cosine_similarity(mat[-1], mat[:-1]).flatten()
                scores = [float(s) for s in sims]
            except Exception:
                pass

        ranked: list[tuple[float, float, dict]] = []
        for idx, c in enumerate(candidates):
            sim = scores[idx]
            score = sim + 0.05 * float(c["quality"])
            ranked.append((score, sim, c))
        ranked.sort(key=lambda trio: trio[0], reverse=True)

        out: list[dict] = []
        for sc, sim, c in ranked[:limit]:
            fetched_iso = datetime.fromtimestamp(float(c["fetched_at"]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            out.append({
                "id": c["id"],
                "url": c["url"],
                "domain": c["domain"],
                "title": c["title"],
                "source": c["source"],
                "chars": c["chars"],
                "quality": round(float(c["quality"]), 3),
                "score": round(float(sc), 3),
                "sim": round(float(sim), 3),
                "fetched_at": c["fetched_at"],
                "fetched_iso": fetched_iso,
                "published_at": c.get("published_at") or "",
                "license": c.get("license") or "Unknown / Attribution-Required",
                "content_hash": (c.get("content_hash") or "")[:16],
                "snippet": self._best_passage(c["text"], terms),
            })
        return out

    def build_digest(self, topic: str = "", limit: int = 40) -> dict:
        if topic.strip():
            docs = self.search(topic, limit=min(24, limit))
            # Re-fetch full text for keyword extraction
            ids = [d["id"] for d in docs]
            with self._lock:
                cur = self._conn.cursor()
                if ids:
                    ph = ",".join("?" for _ in ids)
                    full_rows = [dict(r) for r in cur.execute(f"SELECT * FROM documents WHERE id IN ({ph})", ids).fetchall()]
                else:
                    full_rows = []
        else:
            with self._lock:
                cur = self._conn.cursor()
                full_rows = [
                    dict(r)
                    for r in cur.execute(
                        "SELECT * FROM documents ORDER BY fetched_at DESC LIMIT ?", (limit,)
                    ).fetchall()
                ]

        if not full_rows:
            return {"topic": topic, "doc_count": 0, "keywords": [], "highlights": [], "source_mix": {}}

        word_counts: Counter[str] = Counter()
        source_mix: Counter[str] = Counter()
        for r in full_rows:
            source_mix[r["source"]] += 1
            words = re.findall(r"\b[a-zA-Z]{4,}\b", (r["title"] + " " + r["text"][:1500]).lower())
            for w in set(words):
                if w not in _STOPWORDS:
                    word_counts[w] += 1

        # Highlight top-quality items per category
        sorted_rows = sorted(full_rows, key=lambda r: (r["quality"], r["fetched_at"]), reverse=True)
        highlights = []
        for r in sorted_rows[:10]:
            first_para = r["text"].replace("\n", " ").strip()[:240]
            fetched_iso = datetime.fromtimestamp(float(r["fetched_at"]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            highlights.append({
                "id": r["id"],
                "title": r["title"],
                "url": r["url"],
                "domain": r["domain"],
                "source": r["source"],
                "quality": round(float(r["quality"]), 3),
                "chars": r["chars"],
                "fetched_at": r["fetched_at"],
                "fetched_iso": fetched_iso,
                "published_at": r.get("published_at") or "",
                "license": r.get("license") or "Unknown / Attribution-Required",
                "content_hash": (r.get("content_hash") or "")[:16],
                "summary": first_para + ("..." if len(r["text"]) > 240 else ""),
            })

        return {
            "topic": topic or "All curated streams",
            "doc_count": len(full_rows),
            "generated_at": time.time(),
            "keywords": [{"term": w, "docs": c} for w, c in word_counts.most_common(14)],
            "source_mix": dict(source_mix),
            "highlights": highlights,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
