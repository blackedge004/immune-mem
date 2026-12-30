# ImmuneMem

**Local-first memory for AI agents that knows when to stay quiet. English and Spanish, one SQLite file.**

Zero Docker. Zero paid APIs. Zero outbound sockets. Zero required dependencies (Python 3.10+ stdlib only).

Ask in English about something you saved in Spanish, or the other way round. If nothing stored is relevant, recall returns nothing instead of filling the prompt with near misses.

Results on a held-out set of 200 questions, 70 of which have no answer in memory:

| | Right memory ranked first | Correctly silent | Irrelevant memories per question |
| --- | ---: | ---: | ---: |
| Keyword ranking (ImmuneMem 0.1) | 3.8% | 18.6% | 10.89 |
| ImmuneMem 0.2, no model | 11.5% | 84.3% | 0.09 |
| **ImmuneMem 0.2 + local model** | **66.9%** | **88.6%** | **0.15** |

The questions are deliberately hard: about 88% of the answerable ones share no content word with the memory that answers them. When questions do reuse the saved words, search alone is enough: on the public [LongMemEval-S](#longmemeval-s-public) benchmark, the right chat session is in the top five for 97.0% of 470 questions without any model. [How this was measured](#benchmarks).

---

## Why ImmuneMem?

Most AI coding agents forget past mistakes, silently contradict outdated facts, or ingest poisoned instructions from external tool output. ImmuneMem addresses all three locally in a single SQLite WAL file:

1. **Bi-Temporal Causal DAG (`store.py`, `schema.py`):** Every fact tracks both **valid time** (`valid_from`, `valid_to`) and **transaction time** (`recorded_at`, `superseded_at`). Updates use explicit `evolution` or `correction` supersede modes with recursive-CTE cycle checks and valid-time overlap guards so history is auditable and never silently overwritten.
2. **Disk-Verified Evidence Provenance (`anchors.py`):** Facts anchor to workspace file paths (full file or line spans) with LF-normalized SHA-256 hashes. On recall, anchors are verified live on disk under strict `allowed_roots` containment; edited files are automatically flagged `[STALE]`, penalized in ranking, and recover to `[VERIFIED]` if reverted.
3. **Failure-Vaccine Immune System (`vaccines.py`):** Records `symptom -> root_cause -> verified_fix` vaccines with bounded $O(n)$ wildcard triggers and optional `tool_filter`. Recall and Claude Code hooks inject concise anti-loop warnings before an agent repeats a known error.
4. **Memory Poisoning Defense (`security.py`):** Enforces a 4-tier provenance model (`USER_DIRECT`, `VERIFIED_EXECUTION`, `LOCAL_FILE`, `UNTRUSTED_EXTERNAL`), transport-level trust ceilings, invisible/Tag/Variation-Selector stripping, Cyrillic/Greek homoglyph shadow folding, prompt-injection screening, secret redaction, and CSPRNG nonce context boundaries.
5. **Calibrated Bilingual Recall (`retrieval.py`, `lang.py`, `semantic.py`, `ranker.py`):** English/Spanish word search, plus optional on-device embeddings, fused into one relevance probability with an explicit "nothing relevant" outcome. Provenance, age, and staleness reorder the survivors, 1-hop graph neighbors (`depends_on` / `relates_to`) join them, and everything fits a hard token budget.
6. **Clean Local Transports (`mcp.py`, `hooks.py`, `cli.py`):** Pure binary LF-only stdio JSON-RPC 2.0 MCP server, read-only Claude Code hook adapter (`UserPromptSubmit` / `PreToolUse`), and full `argparse` CLI.

---

## Architecture

```mermaid
flowchart TB
    subgraph Clients["Agent & Host Transports"]
        CLI["CLI (immune-mem)<br/>Local Host (max: USER_DIRECT)"]
        HOOK["Claude Code Hook<br/>UserPromptSubmit / PreToolUse (RO)"]
        MCP["Stdio JSON-RPC 2.0 MCP<br/>External Host (max: LOCAL_FILE)"]
    end

    subgraph Core["src/immune_mem/ (Zero Runtime Deps · Python 3.10+ Stdlib)"]
        SEC["security.py<br/>Trust Caps · Unicode/Homoglyph Defense<br/>Injection Gate · Secret Redaction · Nonce Framing"]
        RANK["ranker.py<br/>Trust + Decay + 1-Hop BFS<br/>Deterministic Token Budget"]
        RETR["retrieval.py + lang.py<br/>English/Spanish Stems · Calibrated Relevance<br/>Abstention"]
        SEM["semantic.py (optional)<br/>Local ONNX Embeddings"]
        VAC["vaccines.py<br/>Failure-Vaccine Engine<br/>O(n) Bounded Wildcard Triggers + IDF"]
        ANC["anchors.py<br/>Disk-Verified Provenance<br/>Root Containment · Anti-UNC/ADS/TOCTOU · SHA-256"]
        STORE["store.py<br/>Bi-Temporal Causal DAG<br/>isolation_level=None · BEGIN IMMEDIATE · Hash-Chained Audit"]
        SCHEMA["schema.py<br/>SQLite WAL + External-Content FTS5<br/>INTEGER PK + uid · Column-Scoped Triggers"]
    end

    DB[("SQLite WAL DB<br/>facts · edges · anchors<br/>vaccines · audit_log<br/>word indexes · vector cache")]
    FS[("Local Workspace Files<br/>(Verified Read-Only)")]

    CLI --> SEC
    CLI --> RANK
    MCP --> SEC
    MCP --> RANK
    HOOK --> RANK
    RANK --> VAC
    RANK --> RETR --> STORE
    RETR -.-> SEM
    RANK --> ANC
    RANK --> STORE
    SEC --> STORE
    SEC --> VAC
    STORE --> SCHEMA --> DB
    VAC --> STORE
    ANC --> FS
```

---

## Installation

Requires **Python 3.10+** with SQLite FTS5 enabled (included in standard Python 3.10–3.12 builds).

```bash
git clone https://github.com/blackedge004/immune-mem.git
cd immune-mem
pip install -e .
```

For development and verification tools (`pytest`, `ruff`, `bandit`):

```bash
pip install -e ".[dev]"
```

For meaning-based recall, add the optional extra and [a local model](#semantic-recall-optional):

```bash
pip install -e ".[semantic]"
```

Verify installation:

```bash
immune-mem --version
```

---

## CLI Quickstart

Global flags (available on every subcommand):
- `--db PATH` (defaults to `$IMMUNE_MEM_DB` or `.immune_mem/memory.db`)
- `--root PATH` (repeatable; defaults to `$IMMUNE_MEM_ROOTS`, required for `--anchor` and `verify`)
- `--lang auto|en|es` (defaults to `$IMMUNE_MEM_LANG` or `auto`, which handles both languages and mixed messages)
- `--model DIR` (defaults to `$IMMUNE_MEM_MODEL`; enables semantic recall)
- `--json` (structured JSON output)

### 1. Add a fact with a disk-verified evidence anchor
```bash
immune-mem --db .immune_mem/memory.db --root . add-fact \
  --scope api --key timeout --value "Gateway timeout is 30s" \
  --kind decision --trust user_direct \
  --anchor src/config.py:10-25
```

### 2. Supersede a fact (bi-temporal `evolution` or `correction`)
```bash
# evolution: keeps historical validity before --valid-from via a capped continuation
immune-mem --db .immune_mem/memory.db supersede \
  --old <FACT_UID> --value "Gateway timeout is 45s" --mode evolution

# correction: replaces the prior belief as an error fix
immune-mem --db .immune_mem/memory.db supersede \
  --old <FACT_UID> --value "Gateway timeout is 25s" --mode correction
```

When you save something close to what is already stored, `add-fact` points it out. If the old fact has a different key and is now outdated, retire it. It stops being recalled but stays in the history:

```console
$ immune-mem add-fact --scope network --key printer_ip --value "The laser printer moved to 192.0.2.35"
Added fact f_6a1e0c52b7d4 (network.printer_ip)
Similar facts already stored. If one is now outdated, close it with:
  immune-mem retire --by f_6a1e0c52b7d4 --uid <uid>
  f029  network.red_impresora: La impresora láser está en 192.0.2.30 con IP reservada; el escáner envía los PDF a una carpeta compa
```

### 3. Record and review failure vaccines
```bash
immune-mem --db .immune_mem/memory.db add-vaccine \
  --symptom "SQLite database is locked during parallel hook reads" \
  --root-cause "Default journal mode or writer holding long implicit transaction" \
  --fix "Use WAL mode, isolation_level=None, and explicit BEGIN IMMEDIATE for writes" \
  --trigger "*database is locked*" --tool-filter Bash

# Vaccines submitted over MCP start as pending_review until approved via CLI:
immune-mem --db .immune_mem/memory.db review-vaccine --list-pending
immune-mem --db .immune_mem/memory.db review-vaccine --approve <VACCINE_UID>
```

### 4. Recall under a token budget (with optional bi-temporal time travel)
```bash
immune-mem --db .immune_mem/memory.db --root . recall \
  "gateway timeout database locked" --budget 350

# Time-travel query
immune-mem --db .immune_mem/memory.db recall "gateway timeout" \
  --as-of-valid 2026-01-15T00:00:00Z \
  --as-of-recorded 2026-01-20T00:00:00Z
```

See why something was or was not recalled:

```console
$ immune-mem recall "when is the boiler inspection due next" --explain
RECALLED p=0.94/0.35 cosine=0.45 stems=boil [f014] home caldera_revision
left out p=0.67/0.35 cosine=0.37 stems=inspection,due [f004] home car_itv_due
left out p=0.11/0.35 cosine=0.27 stems=- [f085] health dentist_visit
```

`p` is the estimated probability of being relevant, followed by the threshold. The car inspection passes the threshold but is left out because the boiler is a much better match.

### 5. Verify anchors and audit integrity
```bash
immune-mem --db .immune_mem/memory.db --root . verify
immune-mem --db .immune_mem/memory.db audit
```

---

## Semantic Recall (optional)

Word search cannot connect "tooth doctor" with "dentist". A local embedding model can. ImmuneMem never downloads one: you put two files in a folder, and everything runs on the CPU.

The supported model is [snowflake-arctic-embed-m-v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v2.0) (multilingual, Apache-2.0, 311 MB in int8):

```bash
mkdir -p models/arctic
BASE=https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v2.0/resolve/main
curl -L -o models/arctic/model_int8.onnx $BASE/onnx/model_int8.onnx
curl -L -o models/arctic/tokenizer.json  $BASE/tokenizer.json

export IMMUNE_MEM_MODEL=$PWD/models/arctic
immune-mem index        # embed existing memories once
immune-mem recall "when do I see the tooth doctor"
```

- **MCP server:** the model loads once and stays warm. New memories are embedded on the next recall, up to 32 at a time.
- **Claude Code hook:** every hook is a new process, so the model adds about 0.9 s to each prompt. Tool-call hooks never load it. If the model is missing or broken, the hook falls back to word search.
- **Another model:** implement the small `Embedder` protocol and refit the weights with `benchmarks/calibrate.py`.

---

## MCP Server Setup (stdio JSON-RPC 2.0)

ImmuneMem ships a pure-stdlib MCP server (`immune-mem mcp-serve`) using binary LF-only newline-delimited JSON framing (`\n`, safe on Windows and POSIX) with protocol negotiation for `2025-03-26` and `2024-11-05`.

### Example MCP Client Configuration

```json
{
  "mcpServers": {
    "immune-mem": {
      "command": "immune-mem",
      "args": [
        "--db", "/path/to/project/.immune_mem/memory.db",
        "--root", "/path/to/project",
        "mcp-serve"
      ]
    }
  }
}
```

### Exposed MCP Tools

| Tool | Description | Notes |
| --- | --- | --- |
| `recall` | Token-budgeted hybrid recall with live SHA-256 disk anchor checks | Wraps output in per-call CSPRNG nonce tags |
| `add_fact` | Store a bi-temporal fact with optional `links` and `anchors`; the answer lists similar facts already stored | Capped at `LOCAL_FILE`; blocks injection payloads |
| `supersede_fact` | Supersede an active fact (`evolution` or `correction`) | Capped at `LOCAL_FILE`; cannot replace what the user stated |
| `retire_fact` | Close a fact that another one, under a different key, made outdated | Cannot touch facts more trusted than `LOCAL_FILE` |
| `add_vaccine` | Propose a failure vaccine (`symptom -> root_cause -> verified_fix`) | Enters `pending_review` until CLI approval |
| `verify_anchors` | Live SHA-256 verification of all persisted evidence anchors | Strict `allowed_roots` containment |
| `audit_status` | SQLite `quick_check`, FTS5 `integrity-check`, and hash-chain verification | Returns structured health report |

---

## Claude Code Hook Setup

The `hook` subcommand reads Claude Code JSON from `stdin` (read-only SQLite hot path; never creates an empty DB if missing; always exits `0` with `{}` on malformed input or no matches) and emits the official `hookSpecificOutput` contract:

- **`UserPromptSubmit`:** `{"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": "<nonce-wrapped>"}}`
- **`PreToolUse`:** `{"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": "<nonce-wrapped>"}}`

The hook only adds context. It never returns a permission decision, so a matching memory cannot approve a command for you.

Example `.claude/settings.json` snippet:

```json
{
  "hooks": {
    "UserPromptSubmit": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "immune-mem --db .immune_mem/memory.db --root . hook --budget 350"
          }
        ]
      }
    ],
    "PreToolUse": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "immune-mem --db .immune_mem/memory.db --root . hook --budget 250"
          }
        ]
      }
    ]
  }
}
```

Pass `--trust-hook-cwd` only if you want the hook to use the payload's `cwd` as the anchor verification root when `--root` is omitted.

---

## How Recall Decides

1. **Find candidates.** The question is reduced to stems (`facturas` → `factur`) after dropping filler words, accents, greetings, and chat shorthand. Each stem is a prefix query on an FTS5 index, so no table scan is needed. In `auto` mode a small built-in glossary also tries the other language (`boiler` ↔ `caldera`).
2. **Estimate relevance.** A logistic model combines rarity-weighted word overlap, the share of the question a memory covers, and, with a model, cosine similarity.
3. **Abstain.** Memories below the threshold are dropped, and so is anything under 75% of the best match's probability. Vaccine triggers you declared always fire.
4. **Order.** `score = relevance * (1 - 0.15 * (1 - trust) - 0.10 * (1 - recency))`, times `0.75` if a disk anchor is `STALE`, `MISSING`, or `BLOCKED`.

Recency half-lives: `preference` / `constraint` = **365 days**, `decision` = **90 days**, `fact` = **30 days**. Trust weights: `USER_DIRECT = 1.00`, `VERIFIED_EXECUTION = 0.85`, `LOCAL_FILE = 0.65`, `UNTRUSTED_EXTERNAL = 0.25`. Graph neighbors score `0.50 * seed_score * neighbor_trust` (max 2 per seed). Ties break on `(-score, -trust_rank, uid)`.

---

## Benchmarks

### Retrieval quality

```bash
python benchmarks/bench_retrieval.py --model models/arctic
```

The corpus is fictional: 160 facts and 40 vaccines, some in English and some in Spanish. The test set has 200 questions (English, Spanish, and mixed chat language), 130 with an answer and 70 without.

| Held-out test set | Hit@1 | Hit@4 | Silence | Hit@1 en / es / mixed | Median time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keyword ranking (0.1) | 3.8% | 6.9% | 18.6% | 2 / 6 / 3 | 6.0 ms |
| 0.2, no model | 11.5% | 14.6% | 84.3% | 10 / 4 / 27 | 5.9 ms |
| 0.2 + local model | 66.9% | 71.5% | 88.6% | 66 / 62 / 77 | 20.0 ms |

What to know when reading these numbers:

- **The test set was not used for tuning.** Weights and thresholds come from `dev.jsonl` (200 questions) and `dev_hard.jsonl` (240). Each set was written separately, without access to the others or to the source code. The test set has been run three times during development, always as a final check.
- **Harder tuning questions helped.** Fitted on `dev.jsonl` alone, the model configuration reached 60.0% hit@1 and 90.0% silence on the test set.
- **Near misses are the weak spot.** On `dev_hard.jsonl`, where half of the unanswerable questions are about something that is *almost* in memory, silence drops to 65.0% (hit@1 is 63.8%).
- **A reranker was tried and left out.** Two multilingual cross-encoders added about 2.5 points in cross-validation, for a second model download and 0.1 to 0.3 s per question.
- **The questions were written by a language model** and are paraphrased on purpose. Your own questions will often reuse words you saved, which is the easy case for word search.
- **Without a model, paraphrases are mostly missed.** That mode is built to avoid noise, not to guess.
- **It still misses.** With the model, a third of these questions do not get the right memory first. `recall --explain` shows why.

### LongMemEval-S (public)

[LongMemEval-S](https://github.com/xiaowu0162/LongMemEval) asks questions about roughly 48 chat sessions each. Every message is stored as one memory, and sessions are ranked by their best message. The 30 questions without an answer are excluded.

```bash
python benchmarks/bench_longmemeval.py longmemeval_s_cleaned.json
```

| No model, 470 questions | Top 1 | Top 3 | Top 5 | Top 10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Any session with the answer | 80.2% | 93.8% | 97.0% | 98.9% | 0.873 |

With the local model, measured on one question in ten (47) because embedding every history takes a while, top 1 goes from 76.6% to 87.2% and top 5 from 93.6% to 95.7%.

Without the model, all the sessions needed for the answer are in the top five for 82.6% of the questions. The weakest group is preferences (83.3% in the top five), where the question hardly ever repeats the words of the chat.

This is retrieval, not question answering, so do not compare it with the accuracy figures some projects publish. It is also an easy benchmark for word search: [another project](https://unpkg.com/open-memex@0.12.0/docs/retrieval-ablation-study.md) reports the same 97.0% for plain BM25. Nothing was tuned on it.

### Outdated facts

`python benchmarks/bench_updates.py` saves 50 new facts under new keys. The fact that became outdated is among the hints in 27 of 30 cases (26 with the model), and 5 of 20 unrelated facts get a needless hint. The thresholds were chosen on these same 50 cases, so expect somewhat less on your data.

### Latency

Windows 11, Python `3.12.10`, no model, from `python benchmarks/bench_immunemem.py` (500 facts, 50 vaccines, 50 anchored files, 98 graph edges):

| Metric | Iterations | p50 | p95 | p99 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Warm in-process `recall()` + live SHA-256 disk check | 100 | **7.228 ms** | 7.306 ms | 7.641 ms | 7.255 ms |
| Cold-start `hook` subprocess (Python startup + read-only query) | 15 | **94.939 ms** | 97.114 ms | 98.350 ms | 95.365 ms |

With 10,000 facts, warm recall without a model took a median of 10.5 ms over 60 questions.

---

## Security & Verification Gates

See [SECURITY.md](SECURITY.md) for the full threat model and defense matrix.

Run all checks locally (mirrored in `.github/workflows/ci.yml` across Ubuntu/Windows and Python 3.10/3.12):

```bash
ruff check src tests benchmarks
bandit -r src -ll
pytest -v
```

Included automated guardrails:
- `tests/test_ast_no_network.py` — AST check guaranteeing zero outbound networking or shell imports in `src/immune_mem/` and `dependencies = []`
- `tests/test_retrieval.py` — bilingual matching, abstention, 0.1 database upgrade, and semantic fallback
- `tests/test_security.py` and `tests/test_retire.py` — redaction of modern credentials, injection in both languages, and trust limits when replacing facts
- `tests/test_anti_leak.py` — structural scan ensuring no personal OS paths, secrets, or real emails enter tracked files
- `tests/test_concurrency.py` — concurrent SQLite WAL read/write stress test
- `tests/test_mcp.py` — real subprocess binary LF-only JSON-RPC 2.0 roundtrip tests
- `tests/test_hooks.py` — real subprocess Claude Code hook JSON tests

---

## Contributing & License

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

Licensed under the [MIT License](LICENSE).
