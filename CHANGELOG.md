# Changelog

## 0.2.0

### Added
- English/Spanish recall with `--lang auto|en|es`: stemming, accent folding, chat shorthand, and a small bilingual glossary.
- Abstention: recall returns nothing when no memory is confidently relevant.
- Optional semantic recall from a local ONNX model (`[semantic]` extra, `--model`, `immune-mem index`).
- `recall --explain` shows the evidence and probability behind each candidate.
- Saving a fact lists similar ones already stored, and `retire` / `retire_fact` closes one that another key made outdated.
- Benchmarks: a held-out retrieval set with two separate tuning sets, the public LongMemEval-S, and outdated-fact detection.

### Security
- The `PreToolUse` hook no longer returns `permissionDecision: "allow"`. In 0.1, any matching memory approved the tool call and skipped the permission prompt. **Upgrade if you use this hook.**
- An agent on MCP can no longer supersede a fact stated by the user.
- Private keys were not redacted when the header named the algorithm (`BEGIN RSA PRIVATE KEY`, `BEGIN OPENSSH PRIVATE KEY`) or when the key was cut short.
- Redaction now covers more tokens (fine-grained GitHub, Google, Slack, GitLab, npm, Hugging Face, PyPI, Stripe, AWS temporary keys), credentials in any URL scheme, quoted JSON keys, prefixed variables such as `DB_PASSWORD`, and Spanish.
- Prompt-injection screening also covers Spanish.

### Changed
- Words inside identifiers are searchable: `dog_profile` now matches "dog".
- `RankedFact.bm25_norm` is now `relevance`; `recall(vaccine_min_score=...)` is now `min_relevance=...`; `normalize_bm25` was removed.
- Databases from 0.1 are upgraded in place the first time they are opened for writing. Read-only access works without upgrading.
