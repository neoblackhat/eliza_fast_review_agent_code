import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Set

try:
    import tomllib  # Python 3.11+
except ImportError:
    tomllib = None  # type: ignore


def load_pyproject_config() -> dict:
    pyproject = Path("pyproject.toml")
    if not pyproject.is_file():
        return {}
    if tomllib is None:
        print(
            "warning: tomllib is unavailable (Python < 3.11); pyproject.toml config ignored",
            file=sys.stderr,
        )
        return {}
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        return data.get("tool", {}).get("eliza", {})
    except Exception:
        return {}


# --- Configuration & Constants ---
CONTEXT_LIST_HINTS = ("messages", "history", "chat_history", "context", "memory")
TRIM_METHOD_HINTS = ("pop", "clear", "trim", "truncate", "compress", "summarize")
BLOCKING_DB_METHODS = {"get", "upsert", "add", "query", "delete", "count", "get_collection"}
BLOCKING_MODULES = {"requests", "urllib"}
BLOCKING_CALLS = {("time", "sleep")}
FORBIDDEN_READ_CALLS = {"get_or_create_collection"}
SAFE_ASYNC_WRAPPERS = {"to_thread", "run_in_executor"}
STATEFUL_CLIENTS = {"AsyncClient", "Client", "ClientSession", "AsyncOpenAI", "OpenAI", "AsyncAnthropic"}

NETWORK_CLIENTS = {"httpx", "aiohttp", "requests", "openai", "anthropic", "client"}
NETWORK_METHODS = {"get", "post", "put", "delete", "patch", "request", "send", "create"}

DANGEROUS_BUILTINS = {"eval", "exec"}
DB_HINTS = ("col", "chroma", "db", "store", "index", "s3", "vector", "qdrant", "pinecone")
SECRET_VAR_HINTS = ("api_key", "secret", "password", "token", "access_key", "private_key")
EXCLUDE_DIRS = {
    ".venv", "venv", ".git", "__pycache__", "build", "dist",
    "node_modules", ".mypy_cache", ".pytest_cache",
}

# Format: # eliza: ignore[ELIZA-004] - reason why this is safe (min 5 chars)
IGNORE_PATTERN = re.compile(r"#\s*eliza:\s*ignore\[([A-Z]+-\d+)\]\s*(?:—|--|-|:)\s*(.{5,})")


@dataclass
class Issue:
    file: str
    line: int
    rule: str
    message: str


@dataclass
class ExceptContext:
    has_raise: bool = False
    has_exception_log: bool = False
    has_error_log: bool = False
    has_warning_log: bool = False


class SeniorElizaVisitor(ast.NodeVisitor):
    def __init__(self, filename: str):
        self.filename = filename
        self.issues: List[Issue] = []
        self._in_async = False
        self._in_safe_wrapper = False
        self._loop_depth = 0
        self._function_stack: List[str] = []
        self._except_stack: List[ExceptContext] = []

    def _warn(self, node: ast.AST, rule_id: str, msg: str) -> None:
        self.issues.append(
            Issue(
                file=self.filename,
                line=getattr(node, "lineno", 0),
                rule=rule_id,
                message=msg,
            )
        )

    # --- Functions & Mutable Defaults (ELIZA-006) ---
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._check_mutable_defaults(node)
        prev_async = self._in_async
        self._in_async = False
        self._function_stack.append(node.name)
        try:
            self.generic_visit(node)
        finally:
            self._function_stack.pop()
            self._in_async = prev_async

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._check_mutable_defaults(node)
        prev_async = self._in_async
        self._in_async = True
        self._function_stack.append(node.name)
        try:
            self.generic_visit(node)
        finally:
            self._function_stack.pop()
            self._in_async = prev_async

    def _check_mutable_defaults(self, node: ast.AST) -> None:
        args = getattr(node, "args", None)
        if not args:
            return
        defaults = list(args.defaults) + [d for d in args.kw_defaults if d is not None]
        for default in defaults:
            if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                self._warn(
                    default,
                    "ELIZA-006",
                    "Mutable default argument (list/dict/set). Use `None` and initialize inside the function.",
                )

    def visit_Expr(self, node: ast.Expr) -> None:
        if isinstance(node.value, ast.Call):
            func_name = self._get_call_name(node.value.func)
            if func_name == "create_task":
                self._warn(
                    node,
                    "ELIZA-017",
                    "Fire-and-forget `asyncio.create_task()` without keeping a reference. "
                    "GC may cancel the task mid-execution and swallow exceptions.",
                )
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self._loop_depth += 1
        self.generic_visit(node)
        self._loop_depth -= 1

    def visit_Await(self, node: ast.Await) -> None:
        if self._loop_depth > 0:
            self._warn(
                node,
                "ELIZA-018",
                "`await` inside a `for` loop executes sequentially (N+1 latency). "
                "Consider batching with `asyncio.gather()` or `asyncio.TaskGroup`.",
            )
        self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> None:
        if isinstance(node.annotation, ast.Name) and node.annotation.id in {"dict", "Any"}:
            if node.arg not in {"kwargs", "args", "metadata", "extra"}:
                self._warn(
                    node,
                    "ELIZA-019",
                    f"Untyped `{node.arg}: {node.annotation.id}` in function signature. "
                    "Use a Pydantic `BaseModel` or `TypedDict` for strict agent state/tool schemas.",
                )
        self.generic_visit(node)

    # --- Calls: Side-effects, Blocking I/O, Unbounded reads, Security, Timeouts ---
    def visit_Call(self, node: ast.Call) -> None:
        func_name = self._get_call_name(node.func)
        root_obj = self._get_root_name(node.func)
        attr_chain = self._get_attr_chain(node.func)
        kw_names = {kw.arg for kw in node.keywords if kw.arg}

        # Track logging calls strictly for the current except block
        if self._except_stack:
            ctx = self._except_stack[-1]
            if func_name == "exception":
                ctx.has_exception_log = True
            elif func_name in {"error", "critical"}:
                if self._has_true_kwarg(node, "exc_info"):
                    ctx.has_exception_log = True
                else:
                    ctx.has_error_log = True
            elif func_name in {"warning", "info", "debug"}:
                ctx.has_warning_log = True

        # ELIZA-001: Side-effect on read
        if func_name in FORBIDDEN_READ_CALLS:
            self._warn(
                node,
                "ELIZA-001",
                f"Calling `{func_name}()` can silently create an empty collection. "
                f"Use `get_collection()` for read/migration operations.",
            )
        if func_name in STATEFUL_CLIENTS and not self._is_in_init():
            self._warn(
                node,
                "ELIZA-015",
                f"Instantiating `{func_name}()` inside a regular function disables connection pooling. "
                "Initialize it once in `__init__` or via lifespan/dependency injection.",
            )
        if func_name in {"run", "Popen", "call", "check_output", "create_subprocess_shell"}:
            if self._has_true_kwarg(node, "shell") or func_name == "create_subprocess_shell":
                self._warn(
                    node,
                    "ELIZA-016",
                    "Subprocess with `shell=True` allows command injection from LLM outputs. "
                    "Pass a list of arguments with `shell=False`.",
                )

        if root_obj in {"pickle", "dill", "yaml"} and func_name in {"load", "loads"}:
            self._warn(
                node,
                "ELIZA-016",
                f"Unsafe deserialization via `{root_obj}.{func_name}()`. "
                "Use `json.loads()` or `yaml.safe_load()` to prevent RCE.",
            )

        # ELIZA-002: Blocking I/O inside async def
        if self._in_async and not self._in_safe_wrapper:
            is_blocking_db = func_name in BLOCKING_DB_METHODS and self._looks_like_db_call(attr_chain)
            is_blocking_mod = root_obj in BLOCKING_MODULES
            is_blocking_call = (root_obj, func_name) in BLOCKING_CALLS
            if is_blocking_db or is_blocking_mod or is_blocking_call:
                call_repr = ".".join(attr_chain) if attr_chain else func_name
                self._warn(
                    node,
                    "ELIZA-002",
                    f"Blocking call `{call_repr}()` inside `async def` blocks the event loop. "
                    f"Wrap it in `await asyncio.to_thread(...)` or use an async client.",
                )

        # ELIZA-003: Unbounded vector DB .get()
        if func_name == "get" and self._looks_like_db_call(attr_chain):
            if "limit" not in kw_names and "ids" not in kw_names:
                self._warn(
                    node,
                    "ELIZA-003",
                    "Unbounded `.get()` without `limit=` or `ids=` loads the entire collection into RAM. "
                    "Fetch data in batches using `limit` and `offset`.",
                )

        # ELIZA-009: print() in production code
        if func_name == "print" and isinstance(node.func, ast.Name):
            self._warn(
                node,
                "ELIZA-009",
                "Use structured `logger` instead of `print()` in production modules.",
            )

        # ELIZA-011: Network / LLM calls without explicit timeout
        if func_name in NETWORK_METHODS and any(c.lower() in NETWORK_CLIENTS for c in attr_chain[:-1]):
            if "timeout" not in kw_names:
                call_repr = ".".join(attr_chain)
                self._warn(
                    node,
                    "ELIZA-011",
                    f"Network/LLM call `{call_repr}()` has no explicit `timeout=`. "
                    "Hanging external APIs will stall the agent indefinitely.",
                )

        # ELIZA-012: Dangerous dynamic execution
        if func_name in DANGEROUS_BUILTINS and isinstance(node.func, ast.Name):
            self._warn(
                node,
                "ELIZA-012",
                f"Dynamic code execution via `{func_name}()` is a critical security risk (RCE). "
                "Use `ast.literal_eval()` or `json.loads()` instead.",
            )

        # ELIZA-014: Unsafe open() usage
        if func_name == "open" and isinstance(node.func, ast.Name):
            if self._in_async and not self._in_safe_wrapper:
                self._warn(
                    node,
                    "ELIZA-014",
                    "Synchronous `open()` inside `async def` blocks the event loop. "
                    "Use `aiofiles` or `asyncio.to_thread()`.",
                )
            else:
                mode = self._get_open_mode(node)
                if "b" not in mode and "encoding" not in kw_names:
                    self._warn(
                        node,
                        "ELIZA-014",
                        "Text `open()` without `encoding='utf-8'` causes platform-dependent bugs.",
                    )

        if func_name in SAFE_ASYNC_WRAPPERS:
            prev = self._in_safe_wrapper
            self._in_safe_wrapper = True
            self.generic_visit(node)
            self._in_safe_wrapper = prev
            return

        self.generic_visit(node)

    # --- Loops: Infinite Agent Loops (ELIZA-013) ---
    def visit_While(self, node: ast.While) -> None:
        is_while_true = isinstance(node.test, ast.Constant) and node.test.value is True
        if is_while_true:
            has_exit = any(
                isinstance(n, (ast.Break, ast.Return, ast.Raise)) for n in ast.walk(node)
            )
            if not has_exit:
                self._warn(
                    node,
                    "ELIZA-013",
                    "`while True:` loop has no `break`, `return`, or `raise`. "
                    "Add a `max_iterations` guard to prevent infinite agent loops.",
                )

        # ELIZA-020: Unbounded messages.append() inside a loop
        appended_vars = set()
        has_trimming = False

        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                func_name = self._get_call_name(child.func)
                root_name = self._get_root_name(child.func).lower()

                if func_name == "append" and any(h in root_name for h in CONTEXT_LIST_HINTS):
                    appended_vars.add(root_name)
                if any(h in func_name.lower() for h in TRIM_METHOD_HINTS):
                    has_trimming = True

            if isinstance(child, ast.Subscript) and isinstance(child.slice, ast.Slice):
                if isinstance(child.value, ast.Name) and any(
                    h in child.value.id.lower() for h in CONTEXT_LIST_HINTS
                ):
                    has_trimming = True

        if appended_vars and not has_trimming:
            self._warn(
                node,
                "ELIZA-020",
                f"Unbounded `.append()` to `{', '.join(appended_vars)}` inside a `while` loop "
                "without trimming. Add a sliding window (`messages[-N:]`) or token-budget "
                "trimmer to prevent context overflow.",
            )

        self.generic_visit(node)

    # --- Exception Handling (ELIZA-004, ELIZA-005, ELIZA-007, ELIZA-010) ---
    def visit_Raise(self, node: ast.Raise) -> None:
        if self._except_stack:
            self._except_stack[-1].has_raise = True
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        # ELIZA-010: Bare except or BaseException
        if node.type is None or (
            isinstance(node.type, ast.Name) and node.type.id == "BaseException"
        ):
            self._warn(
                node,
                "ELIZA-010",
                "Bare `except:` or `except BaseException:` catches SystemExit/KeyboardInterrupt. "
                "Catch `Exception` or a specific error class.",
            )

        # ELIZA-007: Nested try/except inside except
        if len(self._except_stack) > 0:
            self._warn(
                node,
                "ELIZA-007",
                "Nested `try/except` inside an exception handler masks root causes. "
                "Extract cleanup/fallback logic into a dedicated helper.",
            )

        ctx = ExceptContext()
        self._except_stack.append(ctx)
        self.generic_visit(node)
        self._except_stack.pop()

        # ELIZA-004: Silent swallowing (checked strictly on current level)
        if not ctx.has_raise and (
            ctx.has_warning_log or not (ctx.has_error_log or ctx.has_exception_log)
        ):
            self._warn(
                node,
                "ELIZA-004",
                "Exception swallowed without raise (or downgraded to warning/info). "
                "Propagate critical errors or justify why silent fallback is safe.",
            )
        # ELIZA-005: Missing traceback on error log
        if ctx.has_error_log and not ctx.has_exception_log and not ctx.has_raise:
            self._warn(
                node,
                "ELIZA-005",
                "Using logger.error() without exc_info=True or re-raising drops the stack trace. "
                "Use logger.exception() instead.",
            )

    # --- Hardcoded secrets (ELIZA-008) ---
    def visit_Assign(self, node: ast.Assign) -> None:
        self._check_secret_assignment(node.targets, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._check_secret_assignment([node.target], node.value)
        self.generic_visit(node)

    def _check_secret_assignment(self, targets: List[ast.expr], value: ast.expr) -> None:
        if not (isinstance(value, ast.Constant) and isinstance(value.value, str)):
            return
        val = value.value.strip()
        if len(val) < 12:
            return
        if val.startswith(("http", "/", "env:", "${", "<", "mock", "test", "dummy")):
            return
        for target in targets:
            if isinstance(target, ast.Name) and any(
                h in target.id.lower() for h in SECRET_VAR_HINTS
            ):
                self._warn(
                    target,
                    "ELIZA-008",
                    f"Possible hardcoded credential in {target.id}. Load secrets from environment/config.",
                )

    # --- AST Helpers ---
    @staticmethod
    def _get_call_name(func_node: ast.expr) -> str:
        if isinstance(func_node, ast.Name):
            return func_node.id
        if isinstance(func_node, ast.Attribute):
            return func_node.attr
        return ""

    @staticmethod
    def _get_root_name(func_node: ast.expr) -> str:
        curr = func_node
        while isinstance(curr, ast.Attribute):
            curr = curr.value
        return curr.id if isinstance(curr, ast.Name) else ""

    @staticmethod
    def _get_attr_chain(func_node: ast.expr) -> List[str]:
        chain: List[str] = []
        curr = func_node
        while isinstance(curr, ast.Attribute):
            chain.append(curr.attr)
            curr = curr.value
        if isinstance(curr, ast.Name):
            chain.append(curr.id)
        return list(reversed(chain))

    @staticmethod
    def _looks_like_db_call(attr_chain: List[str]) -> bool:
        if len(attr_chain) < 2:
            return False
        obj_parts = [part.lower() for part in attr_chain[:-1] if part not in {"self", "cls"}]
        return any(hint in part for part in obj_parts for hint in DB_HINTS)

    @staticmethod
    def _has_true_kwarg(node: ast.Call, kw_name: str) -> bool:
        for kw in node.keywords:
            if kw.arg == kw_name and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                return True
        return False

    @staticmethod
    def _get_open_mode(node: ast.Call) -> str:
        if (
            len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            return node.args[1].value
        for kw in node.keywords:
            if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                return kw.value.value
        return "r"

    def _is_in_init(self) -> bool:
        """True only when the immediate enclosing function is `__init__`."""
        return bool(self._function_stack) and self._function_stack[-1] == "__init__"


# --- File Discovery, Suppression & Runner (module-level) ---
def _is_ignored(source_lines: List[str], lineno: int, rule_id: str) -> bool:
    for idx in (lineno - 1, lineno - 2):
        if 0 <= idx < len(source_lines):
            match = IGNORE_PATTERN.search(source_lines[idx])
            if match and match.group(1) == rule_id:
                return True
    return False


def _should_skip_path(
    path: Path,
    linter_name: str,
    extra_excludes: Set[str],
    include_tests: bool = False,
) -> bool:
    if path.name == linter_name:
        return True
    if not include_tests and (
        path.name.startswith("test_")
        or "tests" in path.parts
        or "test" in path.parts
    ):
        return True
    all_excludes = EXCLUDE_DIRS | extra_excludes
    if any(part in all_excludes for part in path.parts):
        return True
    return False


def check_file(
    path: Path,
    ignored_rules: Set[str],
    check_all: bool = False,
) -> List[Issue]:
    try:
        source = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return [Issue(str(path), 1, "ELIZA-000", f"File is not valid UTF-8: {exc}")]

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [Issue(str(path), exc.lineno or 1, "ELIZA-000", f"SyntaxError: {exc.msg}")]

    source_lines = source.splitlines()
    visitor = SeniorElizaVisitor(str(path))
    visitor.visit(tree)

    results: List[Issue] = []
    for issue in visitor.issues:
        if not check_all:
            if issue.rule in ignored_rules:
                continue
            if _is_ignored(source_lines, issue.line, issue.rule):
                continue
        results.append(issue)

    return results


def detect_ci_format() -> str:
    if os.getenv("GITHUB_ACTIONS") == "true":
        return "github"
    if os.getenv("GITLAB_CI") == "true":
        return "gitlab"
    return "text"


def detect_git_base_ref() -> str:
    gh_base = os.getenv("GITHUB_BASE_REF")
    if gh_base:
        return f"origin/{gh_base}"
    gl_base = os.getenv("CI_MERGE_REQUEST_TARGET_BRANCH_NAME")
    if gl_base:
        return f"origin/{gl_base}"
    return "origin/main"


def get_git_diff_files(base_ref: str) -> List[Path]:
    cmd = ["git", "diff", "--name-only", "--diff-filter=ACMR", base_ref]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        # Fallback to HEAD if origin/main isn't fetched in a shallow clone
        res = subprocess.run(
            ["git", "diff", "--name-only", "--diff-filter=ACMR", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            print(f"git diff failed: {res.stderr.strip()}", file=sys.stderr)
            sys.exit(2)
    return [Path(p) for p in res.stdout.splitlines() if p.endswith(".py")]


RULES_CATALOG = {
    "ELIZA-000": ("ERROR", "SyntaxError or invalid UTF-8 encoding in Python file"),
    "ELIZA-001": ("ERROR", "Calling `get_or_create_collection()` on read/migration operations"),
    "ELIZA-002": ("ERROR", "Blocking I/O or sync DB call inside `async def` (blocks event loop)"),
    "ELIZA-003": ("ERROR", "Unbounded vector DB `.get()` without `limit=` or `ids=`"),
    "ELIZA-004": ("ERROR", "Exception swallowed without `raise` or error logging"),
    "ELIZA-005": ("ERROR", "`logger.error()` without `exc_info=True` or re-raising (drops traceback)"),
    "ELIZA-006": ("ERROR", "Mutable default argument (`list`/`dict`/`set`) in function signature"),
    "ELIZA-007": ("ERROR", "Nested `try/except` inside an exception handler"),
    "ELIZA-008": ("ERROR", "Possible hardcoded credential/secret in variable assignment"),
    "ELIZA-009": ("WARN",  "Using `print()` instead of structured `logger` in production code"),
    "ELIZA-010": ("ERROR", "Bare `except:` or `except BaseException:` catching system exits"),
    "ELIZA-011": ("ERROR", "Network or LLM API call without an explicit `timeout=`"),
    "ELIZA-012": ("ERROR", "Dynamic code execution via `eval()` or `exec()` (RCE risk)"),
    "ELIZA-013": ("ERROR", "`while True:` loop without `break`, `return`, or `raise`"),
    "ELIZA-014": ("ERROR", "Sync `open()` in `async def` or text `open()` without `encoding='utf-8'`"),
    "ELIZA-015": ("ERROR", "Instantiating stateful HTTP/LLM client outside `__init__` (no pooling)"),
    "ELIZA-016": ("ERROR", "Command injection (`shell=True`) or unsafe deserialization (`pickle`/`yaml.load`)"),
    "ELIZA-017": ("ERROR", "Fire-and-forget `asyncio.create_task()` without keeping a reference"),
    "ELIZA-018": ("WARN",  "Sequential `await` inside a `for` loop (N+1 network latency)"),
    "ELIZA-019": ("WARN",  "Untyped `dict` or `Any` in function signature instead of Pydantic/TypedDict"),
    "ELIZA-020": ("ERROR", "Unbounded `.append()` to message/context list inside a loop without trimming"),
}

WARNING_RULES = {rule_id for rule_id, (sev, _) in RULES_CATALOG.items() if sev == "WARN"}


def format_gitlab_codequality(issues: List[Issue]) -> str:
    report = []
    for i in issues:
        fingerprint = hashlib.md5(f"{i.file}:{i.line}:{i.rule}".encode()).hexdigest()
        severity = "minor" if i.rule in WARNING_RULES else "major"
        report.append(
            {
                "description": f"[{i.rule}] {i.message}",
                "check_name": i.rule,
                "fingerprint": fingerprint,
                "severity": severity,
                "location": {
                    "path": i.file,
                    "lines": {"begin": i.line},
                },
            }
        )
    return json.dumps(report, indent=2, ensure_ascii=False)


def print_rules_catalog() -> None:
    print(f"{'RULE ID':<11} | {'SEVERITY':<8} | DESCRIPTION")
    print("-" * 80)
    for rule_id, (severity, desc) in sorted(RULES_CATALOG.items()):
        print(f"{rule_id:<11} | {severity:<8} | {desc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ELIZA AST Linter for AI Agents")
    parser.add_argument(
        "paths",
        nargs="*",
        help="Files or directories to check (defaults to entire project if --diff is not set)",
    )
    parser.add_argument(
        "-a", "--all",
        action="store_true",
        help="Run ALL rules aggressively: include test files, ignore suppressions, and treat warnings as errors",
    )
    parser.add_argument(
        "--diff",
        action="store_true",
        help="Check only files changed in git diff (see --base-ref to override the base)",
    )
    parser.add_argument(
        "--base-ref",
        default="AUTO",
        help="Base ref for --diff (default: AUTO — detected from CI env or origin/main)",
    )
    parser.add_argument(
        "--format",
        choices=["auto", "text", "json", "github", "gitlab"],
        default="auto",
        help="Output format (default: auto-detects GitHub Actions / GitLab CI)",
    )
    parser.add_argument(
        "--report-file",
        type=Path,
        help="Write report to a file (useful for GitLab artifacts) in addition to stdout",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail (exit code 1) even on warnings",
    )
    parser.add_argument(
        "--ignore",
        default="",
        help="Comma-separated rule IDs to ignore (e.g. ELIZA-009,ELIZA-019)",
    )
    parser.add_argument(
        "--exclude",
        default="",
        help="Comma-separated directory names to exclude (e.g. migrations,legacy)",
    )
    parser.add_argument(
        "--list-rules",
        action="store_true",
        help="Show all available ELIZA lint rules and exit",
    )

    args = parser.parse_args()

    if args.base_ref != "AUTO" and not args.diff:
        parser.error("--base-ref requires --diff")

    if args.list_rules:
        print_rules_catalog()
        sys.exit(0)

    config = load_pyproject_config()

    ignored_rules: Set[str] = set(config.get("ignore", []))
    if args.ignore:
        ignored_rules.update(r.strip() for r in args.ignore.split(",") if r.strip())

    extra_excludes: Set[str] = set(config.get("exclude", []))
    if args.exclude:
        extra_excludes.update(d.strip() for d in args.exclude.split(",") if d.strip())

    if args.all:
        ignored_rules.clear()
        args.strict = True

    out_format = detect_ci_format() if args.format == "auto" else args.format
    linter_name = Path(__file__).name

    raw_targets: List[Path] = []
    if args.diff:
        base_ref = detect_git_base_ref() if args.base_ref == "AUTO" else args.base_ref
        raw_targets = get_git_diff_files(base_ref)
    elif args.paths:
        for p_str in args.paths:
            p = Path(p_str)
            if p.is_dir():
                raw_targets.extend(p.rglob("*.py"))
            elif p.is_file():
                raw_targets.append(p)
            else:
                print(f"Error: path not found: {p_str}", file=sys.stderr)
                sys.exit(2)
    else:
        raw_targets = list(Path(".").rglob("*.py"))

    explicit_files = {Path(p).resolve() for p in args.paths if Path(p).is_file()}

    targets = [
        p
        for p in raw_targets
        if p.is_file()
        and (
            p.resolve() in explicit_files
            or not _should_skip_path(
                p, linter_name, extra_excludes, include_tests=args.all
            )
        )
    ]

    all_issues: List[Issue] = []
    for file_path in targets:
        all_issues.extend(check_file(file_path, ignored_rules=ignored_rules, check_all=args.all))

    output_lines: List[str] = []
    if out_format == "json":
        output_lines.append(
            json.dumps([asdict(i) for i in all_issues], indent=2, ensure_ascii=False)
        )
    elif out_format == "gitlab":
        output_lines.append(format_gitlab_codequality(all_issues))
    elif out_format == "github":
        for i in all_issues:
            level = "warning" if (i.rule in WARNING_RULES and not args.strict) else "error"
            output_lines.append(
                f"::{level} file={i.file},line={i.line},title={i.rule}::{i.message}"
            )
    else:
        for i in all_issues:
            tag = "WARN" if (i.rule in WARNING_RULES and not args.strict) else "ERR "
            output_lines.append(f"{i.file}:{i.line}: [{tag}] [{i.rule}] {i.message}")

    rendered_output = "\n".join(output_lines)

    if args.report_file:
        args.report_file.write_text(rendered_output or "[]", encoding="utf-8")

    if rendered_output:
        print(rendered_output)
    elif out_format == "text":
        print(f"ELIZA check passed ({len(targets)} files checked).")

    if args.strict:
        has_blocking_issues = bool(all_issues)
    else:
        has_blocking_issues = any(i.rule not in WARNING_RULES for i in all_issues)

    sys.exit(1 if has_blocking_issues else 0)


if __name__ == "__main__":
    main()
