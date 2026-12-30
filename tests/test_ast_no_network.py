"""Static AST guardrail verifying zero outbound sockets, exec sinks, and runtime deps."""

from __future__ import annotations

import ast
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "immune_mem"

FORBIDDEN_MODULES = frozenset(
    {
        "socket",
        "http",
        "urllib",
        "urllib3",
        "requests",
        "httpx",
        "aiohttp",
        "ssl",
        "ftplib",
        "smtplib",
        "imaplib",
        "poplib",
        "telnetlib",
        "xmlrpc",
        "webbrowser",
        "subprocess",
        "asyncio",
    }
)

FORBIDDEN_CALLS = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "os.system",
        "os.popen",
        "os.execv",
        "os.execl",
        "importlib.import_module",
    }
)


def _iter_python_files() -> list[Path]:
    return sorted(SRC_ROOT.rglob("*.py"))


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        if parent:
            return f"{parent}.{node.attr}"
    return None


def test_no_forbidden_network_or_exec_imports() -> None:
    violations: list[str] = []
    for path in _iter_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in FORBIDDEN_MODULES:
                        violations.append(f"{path.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top in FORBIDDEN_MODULES:
                    violations.append(f"{path.name}:{node.lineno} from {node.module} import ...")
    assert not violations, f"Forbidden imports detected: {violations}"


def test_no_forbidden_dynamic_calls() -> None:
    violations: list[str] = []
    for path in _iter_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = _dotted_name(node.func)
                if name in FORBIDDEN_CALLS:
                    violations.append(f"{path.name}:{node.lineno} call {name}()")
    assert not violations, f"Forbidden calls detected: {violations}"


def test_zero_runtime_dependencies() -> None:
    pyproject = REPO_ROOT / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    if tomllib is not None:
        data = tomllib.loads(text)
        deps = data.get("project", {}).get("dependencies", [])
        assert deps == [], f"Expected zero runtime dependencies, got: {deps}"
    else:
        assert "dependencies = []" in text
