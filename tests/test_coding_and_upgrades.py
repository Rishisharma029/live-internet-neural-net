"""Tests for code-aware quality filtering, FIM BPE, AST/subprocess verification,
12-task Coding Pass@1 benchmark, surprise replay, and email telemetry updates.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from archive_db import KnowledgeArchive  # noqa: E402
from benchmark_eval import FixedBenchmarkSuite  # noqa: E402
from bpe_experiment import BPEExperimentEngine  # noqa: E402
from brain_v2 import LiveTrainerV2, WebCorpus, quality_breakdown  # noqa: E402
from code_eval import CodingBenchmarkSuite, verify_python_code  # noqa: E402
import email_reporter as er  # noqa: E402
from lora_engine import LiveLoRAEngine  # noqa: E402
from utility_suite import analyze_code  # noqa: E402


def test_code_quality_filter_and_surprise_replay():
    py_snippet = (
        "File: repo/algo.py\nSource: github\n\n"
        "def binary_search(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        if nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    )
    qb = quality_breakdown(py_snippet, source="github")
    assert qb["score"] >= 0.65
    assert qb.get("is_code") is True
    assert qb.get("ast_valid") is True

    corpus = WebCorpus(max_docs=20)
    d_easy = corpus.add_document("https://github.com/a/easy.py", "Easy Code", "github", py_snippet)
    assert d_easy is not None
    d_easy.last_loss = 0.55
    d_hard = corpus.add_document(
        "https://github.com/a/hard.py",
        "Merge Sort",
        "github",
        (
            "File: repo/sort.py\nSource: github\n\n"
            "def merge_sort(values: list[int]) -> list[int]:\n"
            "    if len(values) <= 1:\n"
            "        return values\n"
            "    split = len(values) // 2\n"
            "    left = merge_sort(values[:split])\n"
            "    right = merge_sort(values[split:])\n"
            "    merged: list[int] = []\n"
            "    i = j = 0\n"
            "    while i < len(left) and j < len(right):\n"
            "        if left[i] <= right[j]:\n"
            "            merged.append(left[i])\n"
            "            i += 1\n"
            "        else:\n"
            "            merged.append(right[j])\n"
            "            j += 1\n"
            "    merged.extend(left[i:])\n"
            "    merged.extend(right[j:])\n"
            "    return merged\n"
        ),
    )
    assert d_hard is not None
    d_hard.last_loss = 2.60
    assert d_hard.last_loss > d_easy.last_loss
    batch = corpus.sample_batch(batch_size=2, ctx_len=64)
    assert batch is not None


def test_real_code_ast_and_subprocess_verifier():
    good = "def square(x: int) -> int:\n    return x * x\n"
    res_ok = verify_python_code(good, "assert square(4) == 16\nassert square(-3) == 9")
    assert res_ok["syntax_ok"] is True
    assert res_ok["tests_passed"] is True
    assert "square" in res_ok["functions"]

    bad_syntax = "def broken(x:\n    return x\n"
    res_syn = verify_python_code(bad_syntax, "assert True")
    assert res_syn["syntax_ok"] is False
    assert res_syn["tests_passed"] is False

    wrong_logic = "def square(x: int) -> int:\n    return x + x\n"
    res_fail = verify_python_code(wrong_logic, "assert square(5) == 25")
    assert res_fail["syntax_ok"] is True
    assert res_fail["tests_passed"] is False


def test_coding_benchmark_suite_12_tasks(tmp_path: Path):
    suite = CodingBenchmarkSuite(tmp_path / "code_bench.json")
    assert len(suite.problems) == 12

    res_fail = suite.evaluate(lambda _p: "    return None", engine_name="stub-none", step=10)
    assert res_fail["total"] == 12
    assert res_fail["syntax_ok_pct"] == 100.0
    assert res_fail["pass_at_1_pct"] == 0.0

    # Verify real passing execution for binary_search task cleanly
    def _solve_one(prompt: str) -> str:
        if "def binary_search" in prompt:
            return (
                "    lo, hi = 0, len(nums) - 1\n"
                "    while lo <= hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if nums[mid] == target:\n"
                "            return mid\n"
                "        if nums[mid] < target:\n"
                "            lo = mid + 1\n"
                "        else:\n"
                "            hi = mid - 1\n"
                "    return -1"
            )
        return "    return None"

    res_one = suite.evaluate(_solve_one, engine_name="partial-solver", step=11)
    assert res_one["passed_count"] == 1
    assert res_one["pass_at_1_pct"] == round(1 / 12 * 100.0, 1)


def test_bpe_fim_training_and_completion(tmp_path: Path):
    archive = KnowledgeArchive(tmp_path / "arch.db")
    for idx in range(6):
        archive.upsert_document(
            url=f"https://github.com/org/repo/file_{idx}.py",
            domain="github.com",
            title=f"Code module {idx}",
            source="github",
            text=(
                f"def compute_{idx}(values: list[int]) -> int:\n"
                "    total = 0\n"
                "    for item in values:\n"
                "        total += item * 2\n"
                "    return total\n\n"
                "class Processor:\n"
                "    def run(self, data):\n"
                "        return [x + 1 for x in data]\n"
            ),
            quality=0.88,
            content_hash=f"fimhash_{idx}",
            fetched_at=1000.0 + idx,
        )
    bench = FixedBenchmarkSuite(tmp_path / "bench.json")
    exp = BPEExperimentEngine(archive, bench, tmp_path / "bpe_fim.json", tmp_path / "bpe.pt", vocab_size=300)
    exp.ensure_initialized()
    assert exp._fim_special_ids() is not None
    comp = exp.complete_code("def compute_0(", suffix="return total", max_new_tokens=10)
    assert isinstance(comp, str)


def test_analyze_code_and_lora_code_assist_unloaded(tmp_path: Path):
    archive = KnowledgeArchive(tmp_path / "arch2.db")
    corpus = WebCorpus(max_docs=20)
    trainer = LiveTrainerV2(corpus=corpus, crawler=object())
    out = analyze_code(trainer, "def add(a: int, b: int) -> int:\n    return a + b\n", "assert add(2, 3) == 5")
    assert out["ok"] is True
    assert out["verification"]["syntax_ok"] is True
    assert out["verification"]["tests_passed"] is True

    lora = LiveLoRAEngine(archive=archive, ckpt_path=tmp_path / "lora.pt")
    assist = lora.code_assist(
        "fix",
        "Fix bug",
        code_context="def mul(a, b):\n    return a * b\n",
        tests_code="assert mul(3, 4) == 12",
    )
    assert assist["ok"] is True
    assert assist["verification"]["tests_passed"] is True


def test_email_reporter_includes_code_benchmark():
    trimmed = er._trim_state_for_cloud({
        "step": 85000,
        "code_benchmark": {"best_pass_pct": 41.7, "latest": {"pass_at_1_pct": 41.7, "syntax_ok_pct": 91.7}},
        "bpe_experiment": {"status": "ready", "vocab_size": 4096, "step": 35, "ema_loss": 2.4},
    })
    assert trimmed["code_benchmark"]["latest"]["pass_at_1_pct"] == 41.7
    _, _, html_body = er.build_report({
        "online": True,
        "captured_at": "now",
        "state": trimmed,
        "archive": {},
        "benchmark": {},
    })
    assert "Code Pass@1" in html_body
    assert "41.7%" in html_body
    assert "BPE (4,096)" in html_body
