"""Bilingual analysis, abstention, word index migration, and the optional semantic layer."""

from __future__ import annotations

import io
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import pytest

from immune_mem.cli import main
from immune_mem.hooks import run_hook_stdio
from immune_mem.lang import clean_query, fold, normalize_lang, stem, terms, translations
from immune_mem.models import SupersedeMode
from immune_mem.ranker import recall
from immune_mem.retrieval import find_candidates, index_embeddings
from immune_mem.store import ImmuneStore
from immune_mem.vaccines import add_vaccine


def _uids(store: ImmuneStore, query: str, **kwargs: object) -> list[str]:
    res = recall(store, query, **kwargs)  # type: ignore[arg-type]
    return [f.fact.uid for f in res.facts] + [v.vaccine.uid for v in res.vaccines]


@pytest.fixture
def store(tmp_path: Path):
    with ImmuneStore(tmp_path / "mem.db") as s:
        s.add_fact(scope="home", key="wifi_password_hint", uid="wifi",
                   value="Guest network password is written under the router")
        s.add_fact(scope="casa", key="caldera", uid="boiler",
                   value="La revisión de la caldera toca en noviembre")
        s.add_fact(scope="infra", key="backup_schedule", uid="backup",
                   value="Database backups run nightly at 02:30")
        yield s


@pytest.mark.parametrize(
    ("a", "b"),
    [("batteries", "battery"), ("copias", "copia"), ("calderas", "caldera"),
     ("deploying", "deployed"), ("facturas", "factura"), ("reuniones", "reunion")],
)
def test_inflections_share_a_stem_that_is_a_prefix(a: str, b: str) -> None:
    assert stem(a) == stem(b)
    assert a.startswith(stem(a))


def test_codes_accents_and_noise_words() -> None:
    assert fold("Contraseña") == "contrasena"
    assert "e105" in terms("why do I get E105?")
    assert terms("¿y esto qué es?") == []
    assert terms(clean_query("Buenas tardes!")) == []
    assert stem("boiler") in translations(stem("caldera"))
    assert translations(stem("caldera"), "es") == frozenset()


def test_language_modes(store: ImmuneStore) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_lang("fr")
    assert _uids(store, "cual es la contraseña del router") == ["wifi"]
    assert _uids(store, "when is the boiler review") == ["boiler"]
    assert _uids(store, "when is the boiler review", lang="en") == []


def test_identifier_keys_are_searchable_by_word(store: ImmuneStore) -> None:
    assert _uids(store, "nightly backup schedule") == ["backup"]


@pytest.mark.parametrize(
    "query",
    ["thanks, continue", "vale, sigue con eso", "write a poem about the sea",
     "que tiempo hace en Marte", "'; DROP TABLE facts; --", '"* OR NEAR(', "🙂"],
)
def test_stays_silent_when_nothing_is_relevant(store: ImmuneStore, query: str) -> None:
    res = recall(store, query)
    assert res.context_block == ""
    assert res.estimated_tokens == 0


def test_declared_trigger_fires_regardless_of_relevance(store: ImmuneStore) -> None:
    add_vaccine(store, symptom="Lock contention", root_cause="Long transaction",
                verified_fix="Commit sooner", triggers=("*database is locked*",), uid="lock")
    assert "lock" in _uids(store, "x" * 300 + " sqlite3: database is locked")


def test_superseded_values_are_only_found_by_time_travel(store: ImmuneStore) -> None:
    old = store.add_fact(scope="api", key="gateway_timeout", value="Gateway timeout is 30s",
                         valid_from="2026-01-01T00:00:00Z")
    new, _ = store.supersede_fact(old_uid=old.uid, new_value="Gateway timeout is 45s",
                                  mode=SupersedeMode.EVOLUTION, valid_from="2026-02-01T00:00:00Z")
    assert _uids(store, "gateway timeout") == [new.uid]
    past = recall(store, "gateway timeout", as_of_valid="2026-01-15T00:00:00Z")
    assert [f.fact.value for f in past.facts] == ["Gateway timeout is 30s"]


def _downgrade(db: Path) -> None:
    """Turn a database into one written by version 0.1 (no word indexes, no vectors)."""
    conn = sqlite3.connect(db)
    for name in ("facts_words", "vaccines_words"):
        for suffix in ("ai", "ad", "au"):
            conn.execute(f"DROP TRIGGER {name}_{suffix}")
        conn.execute(f"DROP TABLE {name}")
    conn.execute("DROP TABLE embeddings")
    conn.commit()
    conn.close()


def test_version_0_1_database_reads_and_upgrades(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    with ImmuneStore(db) as s:
        s.add_fact(scope="infra", key="backup_schedule", value="Backups run nightly", uid="b")
        add_vaccine(s, symptom="Printer offline after sleep", root_cause="Stale lease",
                    verified_fix="Reserve its address", uid="v")
    _downgrade(db)
    with ImmuneStore(db, read_only=True) as s:
        assert _uids(s, "backup schedule") == ["b"]
        assert _uids(s, "printer offline") == ["v"]
    with ImmuneStore(db) as s:
        assert [f.uid for f in s.search_fact_words(["backup"])] == ["b"]
        assert [v.uid for v in s.search_vaccine_words(["printer"])] == ["v"]
        assert s.integrity_audit()["ok"]


class FakeEmbedder:
    """Maps texts to two axes: pets or everything else."""

    name = "fake"

    def __init__(self) -> None:
        self.embedded: list[str] = []

    def embed(self, texts: Sequence[str], *, is_query: bool):
        np = pytest.importorskip("numpy")
        if not is_query:
            self.embedded += texts
        pets = ("hound", "canine")
        rows = [[1.0, 0.0] if any(p in t for p in pets) else [0.0, 1.0] for t in texts]
        return np.array(rows, dtype=np.float32)


def test_semantic_layer_finds_paraphrases_and_caches_vectors(store: ImmuneStore) -> None:
    pytest.importorskip("numpy")
    store.add_fact(scope="home", key="hound", value="Biscuit, four years old", uid="dog")
    emb = FakeEmbedder()
    assert _uids(store, "canine companion") == []
    assert _uids(store, "canine companion", embedder=emb) == ["dog"]
    n = len(emb.embedded)
    assert _uids(store, "canine companion", embedder=emb) == ["dog"]
    assert len(emb.embedded) == n, "vectors must be reused"
    assert index_embeddings(store, emb)["removed"] == 0
    store.retract_fact(uid="dog")
    assert _uids(store, "canine companion", embedder=emb) == []


def test_memories_without_vectors_still_match_by_words(
    store: ImmuneStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("numpy")
    monkeypatch.setattr("immune_mem.semantic.cached_vectors", lambda *a, **k: {})
    cands, _, mode = find_candidates(store, "nightly backup schedule", embedder=FakeEmbedder())
    assert mode == "semantic"
    assert cands[0].cosine is None
    assert _uids(store, "nightly backup schedule", embedder=FakeEmbedder()) == ["backup"]


def test_hook_survives_a_broken_model(store: ImmuneStore, tmp_path: Path) -> None:
    payload = {"hook_event_name": "UserPromptSubmit", "prompt": "nightly backup schedule"}
    out = io.BytesIO()
    code = run_hook_stdio(db_path=store.db_path, model_dir=tmp_path / "missing",
                          stdin=io.BytesIO(json.dumps(payload).encode()), stdout=out)
    assert code == 0
    assert "02:30" in json.loads(out.getvalue())["hookSpecificOutput"]["additionalContext"]


def test_cli_explain_and_errors(store: ImmuneStore, capsys: pytest.CaptureFixture[str]) -> None:
    db = ["--db", str(store.db_path)]
    assert main([*db, "recall", "nightly backup schedule", "--explain"]) == 0
    assert "RECALLED" in capsys.readouterr().out
    assert main([*db, "index"]) == 2
    assert "--model" in capsys.readouterr().err
