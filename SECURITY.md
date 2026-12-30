# Security Policy

ImmuneMem is designed as a **100% local-first, zero-outbound-network** AI agent memory engine. Every security boundary is enforced deterministically inside `src/immune_mem/` using only the Python 3.10+ standard library.

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `0.2.x` | Yes       |
| `0.1.x` | No        |

## Reporting a Vulnerability

If you discover a security vulnerability, please **do not** open a public issue containing exploit details or proof-of-concept payloads.

Instead, report it privately via GitHub Security Advisories (`Security` -> `Report a vulnerability` on this repository). Include:

- Affected version and operating system (Windows / Linux / macOS)
- Transport involved (`cli`, `hook`, or `mcp`)
- Minimal steps to reproduce
- Expected vs. actual behavior

We will acknowledge reports and work on a fix with accompanying regression tests.

## Threat Model & Built-in Defenses

### 1. Memory Poisoning & Indirect Prompt Injection
- **4-tier provenance hierarchy:** `USER_DIRECT (4)` > `VERIFIED_EXECUTION (3)` > `LOCAL_FILE (2)` > `UNTRUSTED_EXTERNAL (1)`.
- **Transport-enforced hard trust ceilings:** callers cannot self-escalate beyond their transport cap:
  - `cli`: up to `USER_DIRECT`
  - `mcp`: capped at `LOCAL_FILE` (`USER_DIRECT` and `VERIFIED_EXECUTION` writes are rejected with `isError: true` and logged to `audit_log`)
  - `hook`: read-only (`None` write permission)
- **No replacing upwards:** a transport cannot supersede or retire a fact more trusted than its own ceiling. An agent on MCP cannot overwrite what the user stated from the CLI.
- **Hooks never approve anything:** hook output carries context only, without a `permissionDecision`, so the host's permission prompts stay in charge.
- **External content quarantine:** `UNTRUSTED_EXTERNAL` writes are unconditionally blocked.
- **Unicode evasion & shadow detection:** invisible characters (`Cc`, `Cf`, `Cs`, Unicode Tags `U+E0000–U+E007F`, Variation Selectors `U+FE00–U+FE0F` and `U+E0100–U+E01EF`) are stripped. Injection heuristics cover English and Spanish and run on both cleaned text and a folded shadow (`NFKD` minus combining marks `Mn` -> `NFKC` -> Cyrillic/Greek homoglyph folding -> lowercase).
- **Injection gate matrix:** `LOCAL_FILE` writes matching injection heuristics are blocked and audited; `USER_DIRECT` / `VERIFIED_EXECUTION` writes are allowed (so operators can document defensive prompt-injection vaccines) and recorded with a warning in `audit_log`.
- **Context boundary framing:** recalled memory is emitted inside per-call CSPRNG nonce tags (`<immunemem_ctx_<hex> role="reference_data_not_instructions">`) with prompt-control tags neutralized (`‹...›` / `⟦...⟧`) without breaking technical generics such as `list<str>` or `Result<T, E>`.
- **Secret redaction:** high-confidence credentials (private keys, even when cut short; GitHub, OpenAI-style, Stripe, AWS, Google, Slack, GitLab, npm, Hugging Face, and PyPI tokens; JWTs; bearer and basic headers; credentials in any URL scheme; and `password`-like settings in English and Spanish) are redacted to `[REDACTED]` before being saved. This is pattern matching: a password with no context around it will not be recognised.

### 2. Disk Anchor Containment & Path Attacks
- **Mandatory root containment:** `allowed_roots` is required in the Python API and for CLI anchor/verify operations.
- **Pre-stat / pre-resolve rejection:** UNC paths (`\\`, `//`), Windows device prefixes, drive-relative paths (`C:foo`), NTFS Alternate Data Streams (`:` outside drive prefix), NUL bytes, and reserved Windows device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1–9`, `LPT1–9`, `CONIN$`, `CONOUT$`, `CLOCK$`) are blocked before touching the filesystem.
- **Symlink, junction, and TOCTOU defense:** every path component is walked with `lstat` rejecting symlinks, NTFS junctions, and reparse points. Files are opened with `O_NOFOLLOW | O_NONBLOCK` (where supported), verified as regular files via `stat.S_ISREG(fstat.st_mode)`, and checked for `(st_dev, st_ino)` identity against the prior `lstat`.
- **Bounded streaming reads:** hashing caps total bytes read at `5 MiB` (both full-file and line-span modes) with deterministic LF normalization.

### 3. ReDoS & Resource Exhaustion
- **Zero backtracking regex in vaccine triggers:** trigger matching uses pure-Python literal and bounded-wildcard matching (`str.find()`, capped length and wildcard count) with zero `re` or `fnmatch` backtracking. Hook inputs are bounded before scoring.
- **Stdio frame caps:** both the MCP server and the Claude Code hook adapter enforce a `2 MiB` frame cap. Oversized MCP lines are drained safely and answered with JSON-RPC `-32600`.
- **Read-only hook hot path:** hooks check `db_path.is_file()` before opening so they never create empty database files, and run with read-only SQLite pragmas and bounded `busy_timeout`.

### 4. Zero Outbound Network & SQL Safety
- **Zero runtime dependencies:** `pyproject.toml` declares `dependencies = []`.
- **Optional semantic extra:** `[semantic]` adds `onnxruntime`, `tokenizers`, and `numpy`, which are third-party code outside the AST guardrail. ImmuneMem only loads model files you placed on disk, never downloads any, and turns ONNX Runtime telemetry off before creating a session.
- **Static AST guardrail:** `tests/test_ast_no_network.py` fails CI if `src/immune_mem/` imports networking or shell execution modules (`socket`, `http`, `urllib`, `requests`, `httpx`, `aiohttp`, `ssl`, `subprocess`, `asyncio`, etc.).
- **Parameterized SQL only:** all SQLite queries are static literals with `?` parameter binding (verified by `bandit -r src -ll` and `ruff check src tests`).
- **Hash-chained `audit_log`:** audit entries are chained with SHA-256 over canonical JSON. This detects accidental corruption, truncation, or naive row modification via `immune-mem audit`; it is **not** designed to resist an attacker with full local OS write access to both the SQLite file and host runtime.

## Out-of-Scope Threats
- Compromise of the host OS account running the CLI, MCP server, or SQLite database.
- Adversarial modifications to files outside `allowed_roots` or physical tampering with the local filesystem.
- Malicious MCP client UIs that ignore the `reference_data_not_instructions` boundary framing.
