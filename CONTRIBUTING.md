# Contributing to ImmuneMem

Thank you for contributing to ImmuneMem! This project is committed to staying:

- **100% local-first** with **zero runtime dependencies** (Python 3.10+ standard library only).
- **Zero outbound network sockets** (enforced by `tests/test_ast_no_network.py`).
- **Privacy-clean** (no personal paths, credentials, or private fixtures, enforced by `tests/test_anti_leak.py`).
- **Deterministic and auditable** across Windows, macOS, and Linux.

## Local Setup

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Verification Gates

Every pull request must pass all three checks with zero errors:

```bash
pytest
ruff check src tests benchmarks
bandit -r src -ll
```

## Coding Guidelines

1. Maintain Python **3.10+** compatibility (use `(str, Enum)` and `datetime.timezone.utc`, not 3.11-only stdlib additions).
2. Keep all SQL queries static string literals with `?` parameter binding (no f-string SQL interpolation).
3. Never import networking or shell-execution modules inside `src/immune_mem/`.
4. For vaccine trigger matching, do not introduce backtracking `re` or `fnmatch`. Keep matching strictly $O(n)$.
5. Write tests that cover both happy paths and adversarial/edge cases.
6. Keep commits small, focused, and written in English.
