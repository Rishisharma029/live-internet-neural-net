"""code_eval.py — Real Python AST analysis, isolated subprocess execution verifier,
and locked 12-task Coding Pass@1 Benchmark Suite (zero simulation).
"""

from __future__ import annotations

import ast
from collections.abc import Callable
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time

BUILTIN_CODING_PROBLEMS: list[dict] = [
    {
        "id": "code_two_sum",
        "title": "Two Sum Indices",
        "prompt": (
            "def two_sum(nums: list[int], target: int) -> tuple[int, int] | None:\n"
            "    \"\"\"Return indices (i, j) with i < j where nums[i] + nums[j] == target, else None.\"\"\"\n"
        ),
        "fn_name": "two_sum",
        "tests": (
            "assert two_sum([2, 7, 11, 15], 9) == (0, 1)\n"
            "assert two_sum([3, 2, 4], 6) == (1, 2)\n"
            "assert two_sum([1, 2, 3], 10) is None\n"
        ),
    },
    {
        "id": "code_binary_search",
        "title": "Binary Search Sorted List",
        "prompt": (
            "def binary_search(nums: list[int], target: int) -> int:\n"
            "    \"\"\"Return index of target in sorted list nums, or -1 if absent.\"\"\"\n"
        ),
        "fn_name": "binary_search",
        "tests": (
            "assert binary_search([1, 3, 5, 7, 9], 7) == 3\n"
            "assert binary_search([1, 3, 5, 7, 9], 2) == -1\n"
            "assert binary_search([], 5) == -1\n"
        ),
    },
    {
        "id": "code_is_palindrome",
        "title": "Alphanumeric Palindrome Check",
        "prompt": (
            "def is_palindrome(s: str) -> bool:\n"
            "    \"\"\"Return True if alphanumeric characters of s read the same ignoring case.\"\"\"\n"
        ),
        "fn_name": "is_palindrome",
        "tests": (
            "assert is_palindrome('A man, a plan, a canal: Panama') is True\n"
            "assert is_palindrome('race a car') is False\n"
            "assert is_palindrome(' ') is True\n"
        ),
    },
    {
        "id": "code_valid_parens",
        "title": "Balanced Brackets Validator",
        "prompt": (
            "def valid_parentheses(s: str) -> bool:\n"
            "    \"\"\"Return True if (), [], {} brackets in s are balanced and properly nested.\"\"\"\n"
        ),
        "fn_name": "valid_parentheses",
        "tests": (
            "assert valid_parentheses('()[]{}') is True\n"
            "assert valid_parentheses('([{}])') is True\n"
            "assert valid_parentheses('(]') is False\n"
            "assert valid_parentheses('(((') is False\n"
        ),
    },
    {
        "id": "code_fibonacci_iter",
        "title": "Iterative Fibonacci Number",
        "prompt": (
            "def fibonacci(n: int) -> int:\n"
            "    \"\"\"Return the n-th Fibonacci number where fibonacci(0)==0, fibonacci(1)==1.\"\"\"\n"
        ),
        "fn_name": "fibonacci",
        "tests": (
            "assert fibonacci(0) == 0\n"
            "assert fibonacci(1) == 1\n"
            "assert fibonacci(10) == 55\n"
        ),
    },
    {
        "id": "code_flatten_list",
        "title": "Recursive Nested List Flattener",
        "prompt": (
            "def flatten_list(items: list) -> list:\n"
            "    \"\"\"Recursively flatten nested lists into a single flat list.\"\"\"\n"
        ),
        "fn_name": "flatten_list",
        "tests": (
            "assert flatten_list([1, [2, [3, 4]], 5]) == [1, 2, 3, 4, 5]\n"
            "assert flatten_list([]) == []\n"
            "assert flatten_list([[[]], [1]]) == [1]\n"
        ),
    },
    {
        "id": "code_merge_intervals",
        "title": "Merge Overlapping Intervals",
        "prompt": (
            "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
            "    \"\"\"Merge all overlapping [start, end] intervals and return sorted result.\"\"\"\n"
        ),
        "fn_name": "merge_intervals",
        "tests": (
            "assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]\n"
            "assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]\n"
            "assert merge_intervals([]) == []\n"
        ),
    },
    {
        "id": "code_lcp",
        "title": "Longest Common Prefix",
        "prompt": (
            "def longest_common_prefix(strs: list[str]) -> str:\n"
            "    \"\"\"Return the longest common prefix string among a list of strings.\"\"\"\n"
        ),
        "fn_name": "longest_common_prefix",
        "tests": (
            "assert longest_common_prefix(['flower', 'flow', 'flight']) == 'fl'\n"
            "assert longest_common_prefix(['dog', 'racecar', 'car']) == ''\n"
            "assert longest_common_prefix([]) == ''\n"
        ),
    },
    {
        "id": "code_transpose",
        "title": "Matrix Transpose",
        "prompt": (
            "def matrix_transpose(matrix: list[list[int]]) -> list[list[int]]:\n"
            "    \"\"\"Return the transpose of a rectangular 2D matrix.\"\"\"\n"
        ),
        "fn_name": "matrix_transpose",
        "tests": (
            "assert matrix_transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\n"
            "assert matrix_transpose([]) == []\n"
        ),
    },
    {
        "id": "code_parse_kv",
        "title": "Parse Key=Value Pairs",
        "prompt": (
            "def parse_kv_pairs(line: str) -> dict[str, str]:\n"
            "    \"\"\"Parse semicolon-separated key=value pairs, stripping whitespace.\"\"\"\n"
        ),
        "fn_name": "parse_kv_pairs",
        "tests": (
            "assert parse_kv_pairs('a=1; b = hello ; c=3') == {'a': '1', 'b': 'hello', 'c': '3'}\n"
            "assert parse_kv_pairs('') == {}\n"
        ),
    },
    {
        "id": "code_word_freq",
        "title": "Top Word Frequency Map",
        "prompt": (
            "def count_word_freq(text: str) -> dict[str, int]:\n"
            "    \"\"\"Count lowercase alphabetic word frequencies in text.\"\"\"\n"
        ),
        "fn_name": "count_word_freq",
        "tests": (
            "assert count_word_freq('Hello, hello world!') == {'hello': 2, 'world': 1}\n"
            "assert count_word_freq('') == {}\n"
        ),
    },
    {
        "id": "code_caesar",
        "title": "Caesar Cipher Shift",
        "prompt": (
            "def caesar_cipher(text: str, shift: int) -> str:\n"
            "    \"\"\"Shift ASCII letters in text by shift (preserving case and non-letters).\"\"\"\n"
        ),
        "fn_name": "caesar_cipher",
        "tests": (
            "assert caesar_cipher('Abc-XYZ!', 2) == 'Cde-ZAB!'\n"
            "assert caesar_cipher('Cde-ZAB!', -2) == 'Abc-XYZ!'\n"
        ),
    },
]


def inspect_python_ast(code: str) -> dict:
    """Parse Python code with `ast` and extract real functions, classes, imports, and syntax status."""
    src = (code or "").strip()
    if not src:
        return {"syntax_ok": False, "error": "Empty code", "functions": [], "classes": [], "imports": [], "branches": 0}
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return {
            "syntax_ok": False,
            "error": f"Line {exc.lineno}: {exc.msg}",
            "functions": [],
            "classes": [],
            "imports": [],
            "branches": 0,
        }
    funcs: list[str] = []
    classes: list[str] = []
    imports: list[str] = []
    branches = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append(node.name)
        elif isinstance(node, ast.ClassDef):
            classes.append(node.name)
        elif isinstance(node, ast.Import):
            imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
        elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With)):
            branches += 1
    return {
        "syntax_ok": True,
        "error": "",
        "functions": sorted(set(funcs)),
        "classes": sorted(set(classes)),
        "imports": sorted(set(imports)),
        "branches": branches,
    }


def extract_python_block(raw_output: str, prompt_prefix: str = "", fn_name: str = "") -> str:
    """Normalize generated output into runnable Python code."""
    txt = (raw_output or "").strip()
    fence = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)```", txt, re.IGNORECASE)
    if fence:
        txt = fence.group(1).strip()
    else:
        open_fence = re.search(r"```(?:python|py)?\s*\n([\s\S]+)$", txt, re.IGNORECASE)
        if open_fence:
            txt = open_fence.group(1).strip()

    if prompt_prefix:
        # If generation only produced the function body (no `def fn_name`), prepend prompt signature
        if f"def {fn_name}" not in txt if fn_name else not txt.lstrip().startswith("def "):
            lines = []
            for raw_ln in txt.splitlines():
                if raw_ln.strip() and not raw_ln.startswith((" ", "\t")):
                    lines.append("    " + raw_ln)
                else:
                    lines.append(raw_ln)
            body = "\n".join(lines).rstrip()
            return prompt_prefix.rstrip() + "\n" + (body or "    pass")

    return txt


def verify_python_code(code: str, tests_code: str = "", timeout_sec: float = 2.5) -> dict:
    """Validate AST syntax and execute real unit `assert` tests inside an isolated Python `-I` subprocess."""
    t0 = time.perf_counter()
    ast_info = inspect_python_ast(code)
    if not ast_info["syntax_ok"]:
        return {
            **ast_info,
            "tests_run": False,
            "tests_passed": False,
            "stdout": "",
            "stderr": ast_info["error"],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    if not tests_code.strip():
        return {
            **ast_info,
            "tests_run": False,
            "tests_passed": True,
            "stdout": "",
            "stderr": "",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    test_ast = inspect_python_ast(tests_code)
    if not test_ast["syntax_ok"]:
        return {
            **ast_info,
            "tests_run": False,
            "tests_passed": False,
            "stdout": "",
            "stderr": f"Test syntax error: {test_ast['error']}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    script = code.rstrip() + "\n\n" + tests_code.strip() + "\nprint('__PASS__')\n"
    minimal_env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
    try:
        with tempfile.TemporaryDirectory(prefix="webnet_code_") as tmpdir:
            prog = Path(tmpdir) / "check_solution.py"
            prog.write_text(script, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-I", str(prog)],
                cwd=tmpdir,
                env=minimal_env,
                capture_output=True,
                text=True,
                timeout=max(0.5, min(5.0, float(timeout_sec))),
            )
        passed = proc.returncode == 0 and "__PASS__" in (proc.stdout or "")
        err_out = (proc.stderr or "").strip()
        if not passed and not err_out:
            err_out = f"Exited with code {proc.returncode}"
        return {
            **ast_info,
            "tests_run": True,
            "tests_passed": passed,
            "stdout": (proc.stdout or "").strip()[:500],
            "stderr": err_out[:500],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    except subprocess.TimeoutExpired:
        return {
            **ast_info,
            "tests_run": True,
            "tests_passed": False,
            "stdout": "",
            "stderr": f"Execution timed out after {timeout_sec:.1f}s",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    except Exception as exc:
        return {
            **ast_info,
            "tests_run": True,
            "tests_passed": False,
            "stdout": "",
            "stderr": str(exc)[:300],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


class CodingBenchmarkSuite:
    """Persistent 12-task real unit-test coding benchmark (`syntax_ok %` and `pass@1 %`)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.problems = list(BUILTIN_CODING_PROBLEMS)
        self.status = "idle"
        self.error = ""
        self._lock = threading.Lock()
        self.latest_result: dict | None = None
        self.best_pass_pct: float = 0.0
        self.history: list[dict] = []
        self._load()

    def _load(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.latest_result = data.get("latest_result")
                self.best_pass_pct = float(data.get("best_pass_pct") or 0.0)
                self.history = list(data.get("history") or [])[-30:]
        except Exception:
            pass

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "latest_result": self.latest_result,
                "best_pass_pct": self.best_pass_pct,
                "history": self.history[-30:],
            }
            self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def evaluate(
        self,
        generator_fn: Callable[[str], str],
        engine_name: str,
        step: int = 0,
    ) -> dict:
        """Run all 12 coding problems against real isolated subprocess unit tests."""
        rows: list[dict] = []
        syntax_hits = 0
        pass_hits = 0
        t0 = time.perf_counter()

        for prob in self.problems:
            raw = generator_fn(prob["prompt"])
            candidate = extract_python_block(raw, prob["prompt"], prob["fn_name"])
            verdict = verify_python_code(candidate, prob["tests"], timeout_sec=2.5)
            if verdict["syntax_ok"]:
                syntax_hits += 1
            if verdict["tests_passed"]:
                pass_hits += 1
            rows.append({
                "id": prob["id"],
                "title": prob["title"],
                "fn_name": prob["fn_name"],
                "syntax_ok": verdict["syntax_ok"],
                "passed": verdict["tests_passed"],
                "error": "" if verdict["tests_passed"] else verdict["stderr"][:180],
                "elapsed_ms": verdict["elapsed_ms"],
                "code_preview": candidate[:260],
            })

        total = len(self.problems)
        syntax_pct = round((syntax_hits / max(1, total)) * 100.0, 1)
        pass_pct = round((pass_hits / max(1, total)) * 100.0, 1)
        if pass_pct > self.best_pass_pct:
            self.best_pass_pct = pass_pct

        result = {
            "ts": time.time(),
            "step": int(step),
            "engine": engine_name,
            "total": total,
            "syntax_ok_count": syntax_hits,
            "passed_count": pass_hits,
            "syntax_ok_pct": syntax_pct,
            "pass_at_1_pct": pass_pct,
            "best_pass_pct": self.best_pass_pct,
            "duration_sec": round(time.perf_counter() - t0, 2),
            "problems": rows,
        }
        self.latest_result = result
        self.history.append({
            "step": int(step),
            "engine": engine_name,
            "syntax_ok_pct": syntax_pct,
            "pass_at_1_pct": pass_pct,
        })
        self.status = "ready"
        self.error = ""
        self._save()
        return result

    def run_async(
        self,
        generator_fn: Callable[[str], str],
        engine_name: str,
        step: int = 0,
    ) -> dict:
        with self._lock:
            if self.status == "running":
                return {"ok": True, "started": False, "state": self.state_summary()}
            self.status = "running"
            self.error = ""

        def _worker() -> None:
            try:
                self.evaluate(generator_fn, engine_name=engine_name, step=step)
            except Exception as exc:
                self.status = "error"
                self.error = str(exc)[:220]

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "started": True, "state": self.state_summary()}

    def state_summary(self) -> dict:
        return {
            "status": self.status,
            "error": self.error,
            "total": len(self.problems),
            "best_pass_pct": self.best_pass_pct,
            "latest": self.latest_result,
            "history": list(self.history),
        }
