"""Automated tests for P0 security/crawler safeguards, P1 evaluation/BPE, and P2 RAG/attribution."""

from __future__ import annotations

import asyncio
import gzip
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx

from archive_db import KnowledgeArchive
from benchmark_eval import FixedBenchmarkSuite
from bpe_experiment import BPEExperimentEngine
from brain_v2 import InternetNetV2, LiveTrainerV2, WebCorpus, encode
from gemini_bridge import GeminiWebNetAgent
from grok_trainer import GrokWebNetTrainer
from lora_engine import LiveLoRAEngine
import robots_crawler as rc


def _make_crawler(max_page_bytes: int = 1024, tmp_archive: KnowledgeArchive | None = None):
    corpus = WebCorpus(max_docs=40)
    if tmp_archive is not None:
        corpus.set_archive(tmp_archive)
    logs: list[tuple[str, str]] = []

    def _log(st, det, url="", ok=True):
        logs.append((st, det))

    def _ingest(url, title, source, raw, published_at="", license_name=""):
        return corpus.add_document(
            url=url, title=title, source=source, raw_text=raw,
            published_at=published_at, license_name=license_name,
        )

    bot = rc.RobotsWebCrawler(
        log_fn=_log,
        ingest_fn=_ingest,
        is_visited_fn=lambda u: u in corpus.visited_urls,
        max_page_bytes=max_page_bytes,
        is_blocked_fn=corpus.is_blocked,
    )
    return corpus, bot, logs


# ── P0: Robots rules, Crawl-delay, 429/403, Oversized, Sitemap & Redirect SSRF ──

def test_robots_rules_disallow_allow_and_crawl_delay():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "open404.example.org" and request.url.path == "/robots.txt":
            return httpx.Response(404, text="Not Found")
        if request.url.host == "deny403.example.org" and request.url.path == "/robots.txt":
            return httpx.Response(403, text="Forbidden")
        if request.url.path == "/robots.txt":
            body = (
                "User-agent: *\n"
                "Disallow: /private/\n"
                "Crawl-delay: 20\n\n"
                "User-agent: WebNetBot\n"
                "Disallow: /secret/\n"
                "Allow: /secret/public/\n"
                "Crawl-delay: 25\n"
            )
            return httpx.Response(200, text=body)
        return httpx.Response(200, text="ok")

    async def run():
        _corpus, bot, _ = _make_crawler()
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
            ok1, r1, _ = await bot.check_allowed(client, "https://rules.example.org/secret/hidden")
            assert ok1 is False and "Disallow" in r1

            ok2, _, wait2 = await bot.check_allowed(client, "https://rules.example.org/secret/public/doc")
            assert ok2 is True
            assert bot._domain_state("rules.example.org").crawl_delay >= 25.0
            assert wait2 > 15.0

            ok3, _, _ = await bot.check_allowed(client, "https://open404.example.org/news")
            assert ok3 is True

            ok4, _, _ = await bot.check_allowed(client, "https://deny403.example.org/news")
            assert ok4 is False

    asyncio.run(run())


def test_http_429_backoff_and_repeated_403_pause():
    _corpus, bot, _ = _make_crawler()
    bot._handle_http_status("rate.example.org", 429, "240")
    st429 = bot._domain_state("rate.example.org")
    assert st429.http_429_count == 1
    assert st429.paused_until > time.time() + 200.0
    assert "429" in st429.pause_reason

    bot._handle_http_status("forbid.example.org", 403)
    assert bot._domain_state("forbid.example.org").paused_until == 0.0
    bot._handle_http_status("forbid.example.org", 403)
    st403 = bot._domain_state("forbid.example.org")
    assert st403.paused_until > time.time() + 800.0
    assert "403" in st403.pause_reason


class _ChunkedNoLenStream(httpx.AsyncByteStream):
    def __init__(self, chunk: bytes, repeats: int) -> None:
        self._chunk = chunk
        self._repeats = repeats

    async def __aiter__(self):
        for _ in range(self._repeats):
            yield self._chunk


def test_oversized_pages_aborted_content_length_and_streaming():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        if request.url.path == "/big-header":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html", "Content-Length": "50000"},
                content=b"<html><body>" + b"x" * 2048 + b"</body></html>",
            )
        if request.url.path == "/big-stream":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                stream=_ChunkedNoLenStream(b"a" * 300, 10),
            )
        return httpx.Response(404)

    async def run():
        _corpus, bot, _ = _make_crawler(max_page_bytes=1024)
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
            await bot.get_robots(client, "https://size.example.org/")
            for path in ("/big-header", "/big-stream"):
                bot.domain_states["size.example.org"].next_allowed_at = 0.0
                res = await bot.fetch_url(client, f"https://size.example.org{path}", allow_short_wait=False)
                assert res is None
            assert bot.rejected_oversize == 2

    asyncio.run(run())


def test_sitemap_ssrf_xxe_gzip_bomb_and_redirect_ssrf_blocked():
    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(f"{request.url.host}{request.url.path}")
        if request.url.host in ("127.0.0.1", "169.254.169.254", "10.0.0.5"):
            raise AssertionError(f"SSRF target must never be requested: {request.url}")
        if request.url.path == "/robots.txt":
            if request.url.host == "disallowed-target.example.org":
                return httpx.Response(200, text="User-agent: *\nDisallow: /blocked\n")
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        if request.url.path == "/redir-internal":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1:8000/secret"})
        if request.url.path == "/redir-disallowed":
            return httpx.Response(302, headers={"Location": "https://disallowed-target.example.org/blocked"})
        if request.url.path == "/sitemap-xxe.xml":
            return httpx.Response(200, text='<!DOCTYPE foo [<!ENTITY xxe "boom">]><urlset/>')
        if request.url.path == "/sitemap-bomb.xml.gz":
            huge = b"<urlset>" + (b"x" * (rc.MAX_SITEMAP_BYTES + 4096)) + b"</urlset>"
            return httpx.Response(200, content=gzip.compress(huge))
        if request.url.path == "/sitemap-good.xml":
            xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                '<url><loc>https://good.example.org/older</loc><lastmod>2025-01-01</lastmod></url>'
                '<url><loc>http://169.254.169.254/latest/meta-data/</loc><lastmod>2026-12-02</lastmod></url>'
                '<url><loc>https://good.example.org/newest</loc><lastmod>2026-12-01</lastmod></url>'
                '</urlset>'
            )
            return httpx.Response(200, text=xml)
        return httpx.Response(404)

    assert rc.is_safe_public_url("http://127.0.0.1:8000/test", allow_sitemap_ext=True) is False
    assert rc.is_safe_public_url("http://169.254.169.254/latest/meta-data/", allow_sitemap_ext=True) is False
    assert rc.is_safe_public_url("https://good.example.org/sitemap.xml", allow_sitemap_ext=True) is True

    async def run():
        _corpus, bot, logs = _make_crawler()
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
            # 1. SSRF sitemap must be blocked before any request
            assert await bot.parse_sitemap(client, "http://127.0.0.1:8000/sitemap.xml") == 0
            assert await bot.parse_sitemap(client, "http://169.254.169.254/sitemap.xml") == 0

            # 2. XXE DOCTYPE/ENTITY sitemap blocked
            await bot.get_robots(client, "https://good.example.org/")
            bot.domain_states["good.example.org"].next_allowed_at = 0.0
            assert await bot.parse_sitemap(client, "https://good.example.org/sitemap-xxe.xml") == 0

            # 3. Gzip bomb sitemap aborted cleanly
            bot.domain_states["good.example.org"].next_allowed_at = 0.0
            assert await bot.parse_sitemap(client, "https://good.example.org/sitemap-bomb.xml.gz") == 0
            assert bot.rejected_oversize >= 1

            # 4. Valid sitemap sorts newest <lastmod> first & ignores internal IPs
            bot.domain_states["good.example.org"].next_allowed_at = 0.0
            added = await bot.parse_sitemap(client, "https://good.example.org/sitemap-good.xml")
            assert added == 2
            queued = [u for u, _d, _t in bot.frontier]
            assert queued[0] == "https://good.example.org/newest"
            assert all("169.254" not in u for u in queued)

            # 5. Redirect SSRF to 127.0.0.1 blocked cleanly
            bot.domain_states["good.example.org"].next_allowed_at = 0.0
            r1 = await bot.fetch_url(client, "https://good.example.org/redir-internal", allow_short_wait=False)
            assert r1 is None

            # 6. Cross-origin redirect respecting target robots.txt disallow
            bot.domain_states["good.example.org"].next_allowed_at = 0.0
            r2 = await bot.fetch_url(client, "https://good.example.org/redir-disallowed", allow_short_wait=False)
            assert r2 is None
            assert any("disallowed-target.example.org/robots.txt" in h for h in seen_hosts)

    asyncio.run(run())


# ── P0 + P1: Validation-only docs + Fixed Benchmark + Regression Alerts ───────

def test_validation_only_documents_never_sampled_for_training():
    corpus = WebCorpus(max_docs=50)
    topics = [
        "astronomy", "botany", "cryptography", "dynamics", "ecology", "fluidics",
        "geology", "harmonics", "immunology", "kinematics", "linguistics", "metallurgy",
        "nutrition", "optics", "paleontology", "quantum", "robotics", "seismology",
        "thermodynamics", "urbanism", "virology", "weather", "xenobiology", "zoology",
    ]
    val_only_urls: set[str] = set()
    for i in range(24):
        t = topics[i]
        text = (
            f"Research monograph on {t} and empirical measurement in chapter {i + 10}. "
            f"Careful analysis of {t} reveals structured laws across all the natural phenomena we observe with our team. "
        ) * 14
        doc = corpus.add_document(f"https://train.example.org/d/{i}", f"Doc {i}", "web", text)
        assert doc is not None
        if doc.is_val_only:
            val_only_urls.add(doc.url)
            assert len(doc.tokens) == 0
            assert doc.val_tokens is not None and len(doc.val_tokens) >= 700
    assert len(val_only_urls) >= 1

    for _ in range(40):
        sample = corpus.sample_batch(4, 128)
        assert sample is not None
        assert sample[2].url not in val_only_urls

    exported = corpus.export_state()
    corpus2 = WebCorpus(max_docs=50)
    corpus2.load_state(exported)
    assert {d.url for d in corpus2.docs if d.is_val_only} == val_only_urls


def test_fixed_benchmark_exclusions_domains_and_regression_alert(tmp_path: Path):
    bench = FixedBenchmarkSuite(tmp_path / "fixed_benchmark.json")
    corpus = WebCorpus(max_docs=40)
    hashes, urls = bench.exclusion_sets()
    corpus.set_benchmark_exclusions(hashes, urls)

    # Attempting to ingest benchmark text or URL into training corpus must fail
    first = bench.items[0]
    assert corpus.add_document(first["url"], first["title"], "web", first["text"]) is None
    assert corpus.add_document("https://other.example.org/copy", "Copy", "web", first["text"]) is None

    model = InternetNetV2()
    res0 = bench.evaluate_char_model(model, encode, ctx_len=128, step=10)
    assert res0 is not None
    assert len(res0["domains"]) == 4
    assert res0["regression"]["active"] is False

    # Artificially degrade benchmark state to simulate training regression
    bench.best_overall_loss = res0["bench_loss"] - 0.15
    bench.best_step = 5
    res1 = bench.evaluate_char_model(model, encode, ctx_len=128, step=20)
    assert res1 is not None
    assert res1["regression"]["active"] is True
    assert res1["regression"]["severity"] == "critical"


# ── P2: RAG Evidence Abstention, Attribution & Source Removal ─────────────────

def test_archive_attribution_rag_abstention_and_source_removal(tmp_path: Path):
    archive = KnowledgeArchive(tmp_path / "archive.db")
    corpus, bot, _ = _make_crawler(tmp_archive=archive)
    prose = (
        "PyTorch uses automatic differentiation to compute parameter gradients across transformer blocks "
        "during backpropagation with decoupled AdamW optimization and rotary embeddings. "
    ) * 12
    doc = corpus.add_document(
        url="https://docs.example.org/pytorch-notes",
        title="PyTorch Autograd Notes",
        source="web",
        raw_text=prose,
        published_at="2026-11-15",
        license_name="CC BY 4.0",
    )
    assert doc is not None
    bot.enqueue_url("https://docs.example.org/follow-up", depth=1)

    hits = archive.search("PyTorch automatic differentiation", strict=True)
    assert len(hits) == 1
    assert hits[0]["published_at"] == "2026-11-15"
    assert hits[0]["license"] == "CC BY 4.0"
    assert hits[0]["content_hash"]
    assert hits[0]["fetched_iso"]

    lora = LiveLoRAEngine(archive=archive, ckpt_path=tmp_path / "lora.pt")
    # Relevant question returns extractive citations with attribution
    ok_res = lora.answer_rag("How does PyTorch compute gradients?")
    assert ok_res["sufficient_evidence"] is True
    assert len(ok_res["citations"]) >= 1

    # Unrelated question cleanly abstains instead of hallucinating
    miss_res = lora.answer_rag("What are the recipes for sourdough brioche fermentation?")
    assert miss_res["sufficient_evidence"] is False
    assert "Insufficient evidence" in miss_res["answer"]

    # Remove source by URL and verify purge from archive, retraining queue, frontier, and blocklist
    rem = archive.remove_source(url=doc.url, block_future=True)
    c_rem = corpus.remove_source(url=doc.url)
    f_rem = bot.remove_from_frontier(domain="docs.example.org")
    assert rem["deleted_count"] == 1
    assert c_rem == 1
    assert f_rem == 1
    assert archive.search("PyTorch automatic differentiation", strict=True) == []
    assert corpus.add_document(doc.url, "Re-add attempt", "web", prose) is None
    assert bot.enqueue_url(doc.url, depth=0) is False

    # Domain-level removal blocks entire domain from frontier and archive
    archive.remove_source(domain="docs.example.org", block_future=True)
    assert bot.enqueue_url("https://docs.example.org/another", depth=0) is False
    archive.close()


# ── P1: Experimental BPE vs Char Fair Comparison ──────────────────────────────

def test_bpe_experiment_trains_and_compares_fairly(tmp_path: Path):
    archive = KnowledgeArchive(tmp_path / "bpe_arch.db")
    bench = FixedBenchmarkSuite(tmp_path / "bench.json")
    for idx in range(6):
        archive.upsert_document(
            url=f"https://ml.example.org/p/{idx}",
            domain="ml.example.org",
            title=f"Transformer Paper {idx}",
            source="arxiv",
            text=("Neural networks learn distributed representations over sequences via self-attention layers. " * 20),
            quality=0.85,
            content_hash=f"hash{idx}",
            fetched_at=time.time(),
            published_at="2026-11-20",
            license_name="arXiv License / CC",
        )

    corpus = WebCorpus(max_docs=20)
    trainer = LiveTrainerV2(corpus=corpus, crawler=object(), benchmark=bench)
    exp = BPEExperimentEngine(
        archive=archive,
        benchmark=bench,
        tok_path=tmp_path / "bpe.json",
        ckpt_path=tmp_path / "bpe.pt",
        vocab_size=256,
    )
    summary = exp.run_comparison_sync(trainer, train_steps=2)
    assert summary["status"] == "ready"
    comp = summary["comparison"]
    assert comp is not None
    assert comp["bpe"]["bpb"] > 0
    assert comp["char"]["bpb"] > 0
    assert comp["bpe"]["chars_per_token"] >= 1.0
    archive.close()


# ── Gemini × WebNet Neural Tool Bridge ────────────────────────────────────────

def test_gemini_agent_calls_webnet_tools(tmp_path: Path):
    from types import SimpleNamespace

    archive = KnowledgeArchive(tmp_path / "gem_arch.db")
    bench = FixedBenchmarkSuite(tmp_path / "gem_bench.json")
    corpus = WebCorpus(max_docs=20)
    corpus.set_archive(archive)
    corpus.add_document(
        url="https://ai.example.org/rope",
        title="RoPE Notes",
        source="web",
        raw_text=("Rotary position embeddings encode relative distances inside self-attention queries and keys cleanly. " * 10),
        published_at="2026-12-01",
        license_name="CC BY 4.0",
    )
    trainer = LiveTrainerV2(corpus=corpus, crawler=object(), benchmark=bench)
    bpe_exp = BPEExperimentEngine(archive, bench, tmp_path / "tok.json", tmp_path / "bpe.pt", vocab_size=256)

    call_count = {"n": 0}

    class _FakeModels:
        def generate_content(self, model, contents, config):
            call_count["n"] += 1
            if call_count["n"] == 1:
                fc = SimpleNamespace(name="webnet_predict_next", args={"prompt": "Rotary ", "max_new_tokens": 16})
                return SimpleNamespace(function_calls=[fc], candidates=[SimpleNamespace(content=None)], text="")
            return SimpleNamespace(function_calls=[], candidates=[], text="WebNet predicted a continuation and checked step status.")

    fake_client = SimpleNamespace(models=_FakeModels())
    agent = GeminiWebNetAgent(
        trainer=trainer,
        archive=archive,
        crawler=object(),
        benchmark=bench,
        bpe_exp=bpe_exp,
        crawl_wake_fn=lambda: None,
        env_path=tmp_path / ".env",
        client_factory=lambda: fake_client,
    )
    # Without API key & real client, missing-key guard works cleanly
    no_key_agent = GeminiWebNetAgent(
        trainer=trainer, archive=archive, crawler=object(), benchmark=bench, bpe_exp=bpe_exp,
        crawl_wake_fn=None, env_path=tmp_path / ".env_missing",
    )
    if not no_key_agent.state_summary()["configured"]:
        err = no_key_agent.ask("Hello")
        assert err["ok"] is False and err.get("needs_key") is True

    res = agent.ask("Predict from 'Rotary ' using WebNet")
    assert res["ok"] is True
    assert len(res["tool_trace"]) == 1
    assert res["tool_trace"][0]["tool"] == "webnet_predict_next"
    assert "predicted" in res["answer"].lower()
    archive.close()


# ── xAI Grok Autonomous Training Controller ──────────────────────────────────

def test_grok_trainer_curriculum_and_credits_guard(tmp_path: Path):
    import json

    archive = KnowledgeArchive(tmp_path / "grok_arch.db")
    bench = FixedBenchmarkSuite(tmp_path / "grok_bench.json")
    corpus = WebCorpus(max_docs=20)
    corpus.set_archive(archive)

    class _DummyCrawler:
        def __init__(self):
            self.source_counts = {"grok-teacher": 0}
            self.queued = []

        def enqueue_user_input(self, q):
            self.queued.append(q)
            return "topic"

    crawler = _DummyCrawler()
    trainer = LiveTrainerV2(corpus=corpus, crawler=crawler, benchmark=bench)
    bpe_exp = BPEExperimentEngine(archive, bench, tmp_path / "tok.json", tmp_path / "bpe.pt", vocab_size=256)
    env_file = tmp_path / ".env"
    env_file.write_text("XAI_API_KEY=xai-test-dummy\n", encoding="utf-8")

    # 1. Test credits-exhausted 403 error sets status='needs_credits' cleanly
    t403 = httpx.MockTransport(
        lambda req: httpx.Response(403, json={"code": "permission-denied", "error": "team doesn't have any credits yet"})
    )
    g403 = GrokWebNetTrainer(
        trainer=trainer, archive=archive, crawler=crawler, benchmark=bench,
        bpe_exp=bpe_exp, lora_engine=None, crawl_wake_fn=None, env_path=env_file, transport=t403,
    )
    err_res = g403.run_training_cycle()
    assert err_res["ok"] is False
    assert err_res["needs_credits"] is True
    assert g403.status == "needs_credits"

    # 2. Test full autonomous cycle injecting lesson + tuning LR + queuing crawl
    turn = {"i": 0}
    lesson_body = (
        "Python context managers guarantee deterministic resource cleanup even when exceptions occur inside nested blocks. "
        "By implementing __enter__ and __exit__ methods, file handles, network sockets, and database locks close reliably. "
        "Asynchronous workflows pair async with statements and asyncio TaskGroups for structured concurrency across servers."
    ) * 2

    def ok_handler(req: httpx.Request) -> httpx.Response:
        turn["i"] += 1
        if turn["i"] == 1:
            return httpx.Response(200, json={
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "t1", "type": "function", "function": {"name": "get_webnet_diagnostics", "arguments": "{}"}},
                            {"id": "t2", "type": "function", "function": {"name": "tune_hyperparams", "arguments": json.dumps({"lr_scale": 1.25})}},
                            {"id": "t3", "type": "function", "function": {"name": "inject_training_lesson", "arguments": json.dumps({"domain": "Code & Tech", "title": "Python Context Managers", "content": lesson_body})}},
                            {"id": "t4", "type": "function", "function": {"name": "dispatch_web_crawl", "arguments": json.dumps({"target": "python asyncio structured concurrency"})}},
                        ],
                    }
                }]
            })
        return httpx.Response(200, json={
            "choices": [{
                "message": {"role": "assistant", "content": "Injected Python lesson, set lr_scale=1.25, and queued crawl."}
            }]
        })

    g_ok = GrokWebNetTrainer(
        trainer=trainer, archive=archive, crawler=crawler, benchmark=bench,
        bpe_exp=bpe_exp, lora_engine=None, crawl_wake_fn=None, env_path=env_file,
        transport=httpx.MockTransport(ok_handler),
    )
    res = g_ok.run_training_cycle()
    assert res["ok"] is True
    assert g_ok.cycles_completed == 1
    assert g_ok.lessons_injected == 1
    assert trainer.lr_scale == 1.25
    assert len(corpus.docs) == 1
    assert corpus.docs[0].source == "grok-teacher"
    assert crawler.queued == ["python asyncio structured concurrency"]
    archive.close()


# ── Free Self-Training Curriculum & Multi-Domain Parallelism ──────────────────

def test_adaptive_domain_curriculum_and_distinct_frontier():
    corpus, bot, _ = _make_crawler()
    bot.enqueue_url("https://a.example.org/p1", depth=0)
    bot.enqueue_url("https://a.example.org/p2", depth=0)
    bot.enqueue_url("https://b.example.org/p1", depth=0)
    bot.enqueue_url("https://c.example.org/p1", depth=0)

    batch = bot._pop_ready_distinct_domains(max_items=3)
    domains = [u.split("/")[2] for u, _, _ in batch]
    assert len(batch) == 3
    assert len(set(domains)) == 3  # Strictly 1 URL per distinct domain in parallel batch

    boosts = corpus.set_domain_boosts([
        {"domain": "Science & AI", "loss": 1.60},
        {"domain": "Encyclopedia", "loss": 1.80},
        {"domain": "Code & Tech", "loss": 2.15},
        {"domain": "Literature", "loss": 2.20},
    ])
    assert boosts["Science & AI"] == 1.0
    assert boosts["Code & Tech"] > boosts["Science & AI"]
    assert boosts["Literature"] >= boosts["Code & Tech"]


def test_domain_balanced_eviction_and_replay_preserves_code_tech():
    from brain_v2 import infer_macro_domain

    assert infer_macro_domain("web", "https://docs.python.org/3/library/asyncio.html") == "Code & Tech"
    assert infer_macro_domain("web", "https://pytorch.org/blog/fast-attention") == "Science & AI"

    corpus = WebCorpus(max_docs=10)
    code_urls = []
    code_topics = ["asyncio", "sqlite", "compiler", "sockets"]
    for i, topic in enumerate(code_topics):
        u = f"https://docs.python.org/3/mod_{i}.html"
        code_urls.append(u)
        body = (
            f"The {topic} subsystem handles structured execution with explicit error bounds "
            f"and clear memory ownership across concurrent tasks in module {i}. "
            f"When developers profile throughput under load, deterministic scheduling and "
            f"zero-copy buffers improve tail latency across worker pools for {topic} version {i}. "
            f"Always check cancellation tokens, resource cleanup handlers, and timeouts cleanly."
        )
        assert corpus.add_document(u, f"Python Mod {i}", "web", body) is not None

    sci_topics = ["diffusion", "transformers", "thermodynamics", "optics", "genomics",
                  "topology", "magnetism", "catalysis", "astrophysics", "neuroscience"]
    for i, topic in enumerate(sci_topics):
        body = (
            f"Recent experiments in {topic} reveal how conservation laws and scaling exponents "
            f"govern complex behavior across laboratory measurements in study {i}. "
            f"By combining stochastic modeling with controlled empirical probes, researchers "
            f"verify the predicted boundary conditions and stability thresholds for {topic} trial {i}."
        )
        assert corpus.add_document(
            f"https://arxiv.org/abs/2601.{i:05d}", f"Science Paper {i}", "arxiv", body
        ) is not None

    counts = corpus.domain_counts()
    assert counts["Code & Tech"] >= 2  # Protected from Science & AI FIFO flood

    # Removing one Code & Tech doc and replaying it via replay_from_archive restores it cleanly
    corpus.remove_source(url=code_urls[0])
    replay_body = (
        "When debugging asynchronous pipelines in Python, isolating the event loop and checking "
        "which coroutine holds a lock prevents silent deadlock across producer and consumer queues. "
        "Adding structured timeouts, bounded buffers, and graceful task cancellation guarantees "
        "predictable shutdown behavior even when upstream sockets drop unexpectedly."
    )
    replayed = corpus.replay_from_archive([
        {
            "url": code_urls[0],
            "title": "Python Mod 0",
            "source": "stackexchange",
            "text": replay_body,
        }
    ])
    assert replayed == 1
