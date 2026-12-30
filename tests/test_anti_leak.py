"""Automated anti-leak test using ONLY generic structural patterns.

Never embeds personal names, paths, or secrets as literal test strings.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Generic structural detectors (zero private literals).
LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "windows_user_path",
        re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9._-]+", re.IGNORECASE),
    ),
    (
        "macos_user_path",
        re.compile(r"/Users/(?!alice\b|bob\b|runner\b|<)[A-Za-z0-9._-]+"),
    ),
    (
        "linux_home_path",
        re.compile(r"/home/(?!alice\b|bob\b|runner\b|user\b|<)[A-Za-z0-9._-]+"),
    ),
    (
        "private_key_header",
        re.compile(r"-----BEGIN (?:[A-Z0-9]+ ){0,3}PRIVATE KEY(?: BLOCK)?-----"),
    ),
    (
        "github_token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,})"),
    ),
    (
        "openai_or_sk_token",
        re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b"),
    ),
    (
        "aws_access_key",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ),
    (
        "other_service_token",
        re.compile(
            r"\b(?:AIza[0-9A-Za-z_-]{35}|xox[abeoprs]-[A-Za-z0-9-]{10,}|glpat-[A-Za-z0-9_-]{20,}|"
            r"npm_[A-Za-z0-9]{36}|hf_[A-Za-z0-9]{30,})"
        ),
    ),
    (
        "non_example_email",
        re.compile(
            r"\b[A-Za-z0-9._%+-]+@(?!example\.com\b|example\.org\b|users\.noreply\.github\.com\b)"
            r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        ),
    ),
)

EXCLUDED_FILES = frozenset({"tests/test_anti_leak.py"})


def _tracked_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    paths: list[Path] = []
    for line in result.stdout.splitlines():
        rel = line.strip()
        if not rel or rel in EXCLUDED_FILES:
            continue
        p = REPO_ROOT / rel
        if p.is_file():
            paths.append(p)
    return paths


def test_no_private_paths_or_secrets_in_tracked_files() -> None:
    findings: list[str] = []
    for path in _tracked_files():
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        for label, pattern in LEAK_PATTERNS:
            for match in pattern.finditer(content):
                # Allow safe placeholder forms like C:/Users/<user>
                snippet = match.group(0)
                if "<" in snippet or ">" in snippet or "example" in snippet.lower():
                    continue
                lineno = content.count("\n", 0, match.start()) + 1
                findings.append(f"{rel}:{lineno} [{label}]")
    assert not findings, f"Potential data leaks detected: {findings}"


def test_runtime_and_model_artifacts_are_not_tracked() -> None:
    forbidden_suffixes = (".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3", ".onnx")
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    bad = sorted(
        f for f in tracked if f.endswith(forbidden_suffixes) or f.startswith("models/")
    )
    assert not bad, f"Runtime or model artifacts tracked in git: {bad}"
