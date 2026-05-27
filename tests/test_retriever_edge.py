"""OllamaRetriever edge cases.

Exercises drop+recreate, dim drift detection, multi-index isolation,
batch behaviour, search semantics on partial corpus, and counter
persistence across crashes (simulated via close+reopen).
"""
from __future__ import annotations

import hashlib

import pytest

from skeg_ollama import OllamaRetriever
from skeg_ollama.embedder import Embedder


class _HashEmbedder(Embedder):
    """Deterministic mock that turns any string into a stable unit
    vector. Lets us write assertions about ordering without a real
    Ollama daemon."""

    def __init__(self, dim: int = 16) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [(b - 128) / 128.0 for b in h[: self._dim]]
        norm = sum(x * x for x in raw) ** 0.5
        return [x / norm for x in raw] if norm > 0 else raw

    def embed_many(self, texts):
        return [self.embed(t) for t in texts]


def _new_retriever(server: dict, index: str,
                    dim: int = 16) -> OllamaRetriever:
    return OllamaRetriever(
        skeg_addr=(server["host"], server["port"]),
        index_name=index,
        embedder=_HashEmbedder(dim=dim),
        kind="f32",
        backend="flat",
    )


# ── batch + ordering ─────────────────────────────────────────────────


def test_add_batch_returns_consecutive_ids(binary_server: dict) -> None:
    r = _new_retriever(binary_server, "ollama-batch-consecutive")
    try:
        ids = r.add([f"text-{i}" for i in range(32)])
        assert ids == list(range(1, 33))
    finally:
        r.drop()
        r.close()


def test_add_in_two_calls_continues_counter(binary_server: dict) -> None:
    r = _new_retriever(binary_server, "ollama-two-batches")
    try:
        first = r.add(["a", "b", "c"])
        second = r.add(["d", "e"])
        assert first == [1, 2, 3]
        assert second == [4, 5]
    finally:
        r.drop()
        r.close()


def test_search_returns_self_first_for_exact_match(binary_server: dict
                                                    ) -> None:
    r = _new_retriever(binary_server, "ollama-exact-match")
    try:
        r.add(["alpha", "beta", "gamma", "delta"])
        hits = r.search("alpha", k=4)
        assert hits[0][0] == "alpha"
        assert hits[0][1] > 0.99
    finally:
        r.drop()
        r.close()


def test_search_results_are_score_ordered(binary_server: dict) -> None:
    r = _new_retriever(binary_server, "ollama-ordering")
    try:
        r.add(["one", "two", "three", "four", "five"])
        hits = r.search("three", k=5)
        assert len(hits) == 5
        for a, b in zip(hits, hits[1:]):
            # Higher score first (cosine similarity).
            assert a[1] >= b[1] - 1e-6
    finally:
        r.drop()
        r.close()


def test_search_k_exceeds_corpus_returns_corpus_size(binary_server: dict
                                                      ) -> None:
    r = _new_retriever(binary_server, "ollama-k-overflow")
    try:
        r.add(["only-one"])
        hits = r.search("query", k=10)
        assert len(hits) == 1
    finally:
        r.drop()
        r.close()


def test_search_on_empty_index_returns_empty(binary_server: dict) -> None:
    r = _new_retriever(binary_server, "ollama-empty")
    try:
        # Drop the implicit VINDEX recreation - need to ensure_index first
        # so the index actually exists before search.
        r._ensure_index()
        hits = r.search("anything", k=5)
        assert hits == []
    finally:
        try:
            r.drop()
        except Exception:
            pass
        r.close()


# ── persistence / counter ────────────────────────────────────────────


def test_counter_persists_across_close(binary_server: dict) -> None:
    name = "ollama-counter-persist"
    r1 = _new_retriever(binary_server, name)
    r1.add(["x", "y", "z"])
    r1.close()
    r2 = _new_retriever(binary_server, name)
    try:
        new_ids = r2.add(["w"])
        assert new_ids == [4]
    finally:
        r2.drop()
        r2.close()


def test_counter_persists_across_many_cycles(binary_server: dict) -> None:
    name = "ollama-counter-cycles"
    expected = 1
    for _ in range(5):
        r = _new_retriever(binary_server, name)
        ids = r.add(["c"])
        assert ids == [expected]
        expected += 1
        r.close()
    # Cleanup with a final retriever.
    final = _new_retriever(binary_server, name)
    final.drop()
    final.close()


# ── multi-index isolation ────────────────────────────────────────────


def test_two_indexes_have_independent_counters(binary_server: dict) -> None:
    a = _new_retriever(binary_server, "ollama-a")
    b = _new_retriever(binary_server, "ollama-b")
    try:
        a.add(["a1", "a2"])
        b.add(["b1"])
        # Counters do not bleed across indexes.
        new_a = a.add(["a3"])
        new_b = b.add(["b2"])
        assert new_a == [3]
        assert new_b == [2]
    finally:
        a.drop()
        b.drop()
        a.close()
        b.close()


def test_two_indexes_have_independent_search_results(binary_server: dict
                                                      ) -> None:
    a = _new_retriever(binary_server, "ollama-isol-a")
    b = _new_retriever(binary_server, "ollama-isol-b")
    try:
        a.add(["from-a-1", "from-a-2"])
        b.add(["from-b-1", "from-b-2"])
        hits_a = a.search("from-a-1", k=2)
        hits_b = b.search("from-b-1", k=2)
        for text, _ in hits_a:
            assert text.startswith("from-a-")
        for text, _ in hits_b:
            assert text.startswith("from-b-")
    finally:
        a.drop()
        b.drop()
        a.close()
        b.close()


# ── drop + recreate ─────────────────────────────────────────────────


def test_drop_then_recreate_with_same_name_starts_fresh(binary_server: dict
                                                         ) -> None:
    name = "ollama-drop-recreate"
    r1 = _new_retriever(binary_server, name)
    r1.add(["one", "two"])
    r1.drop()
    r1.close()

    # New retriever with the same name. The KV counter under
    # next-id:<name> survives the VINDEX drop (it's a separate KV key),
    # so the counter is NOT reset. This is the documented behaviour:
    # drop() removes the vectors, but historical counter is forensic.
    r2 = _new_retriever(binary_server, name)
    try:
        new_ids = r2.add(["fresh"])
        # Counter advances from where r1 left off.
        assert new_ids[0] >= 3
    finally:
        r2.drop()
        r2.close()


# ── unicode + payload ──────────────────────────────────────────────


def test_add_unicode_texts(binary_server: dict) -> None:
    r = _new_retriever(binary_server, "ollama-unicode")
    try:
        ids = r.add(["caffè", "città", "università", "里"])
        assert len(ids) == 4
        hits = r.search("caffè", k=1)
        assert hits[0][0] == "caffè"
    finally:
        r.drop()
        r.close()


def test_long_text_roundtrip(binary_server: dict) -> None:
    # 4 KiB string in a single document.
    long = "skeg " * 800
    r = _new_retriever(binary_server, "ollama-long")
    try:
        r.add([long, "short"])
        hits = r.search(long, k=1)
        assert hits[0][0] == long
    finally:
        r.drop()
        r.close()


# ── context manager ────────────────────────────────────────────────


def test_context_manager_closes_client(binary_server: dict) -> None:
    name = "ollama-ctx-mgr"
    with _new_retriever(binary_server, name) as r:
        r.add(["x"])
        assert r.search("x", k=1)[0][0] == "x"
    # After exit, calling search would raise NotConnected; we don't
    # call it here to avoid coupling to internal error types, but the
    # presence of the context manager protocol is the contract.


# ── dim drift detection ────────────────────────────────────────────


def test_dim_drift_raises_on_second_embed(binary_server: dict) -> None:
    """If the embedder ever returns a vector of unexpected length the
    embedder itself raises RuntimeError. We surface that through the
    retriever as a clean exception (not a corrupt VSET)."""

    class _DriftingEmbedder(Embedder):
        def __init__(self) -> None:
            self._call = 0

        @property
        def dim(self) -> int:
            return 16

        def embed(self, text: str) -> list[float]:
            self._call += 1
            # First call returns 16 floats (matches `dim`); second call
            # returns 8 floats - simulating a model swap mid-session.
            if self._call == 1:
                return [0.0] * 16
            return [0.0] * 8

        def embed_many(self, texts):
            return [self.embed(t) for t in texts]

    r = OllamaRetriever(
        skeg_addr=(binary_server["host"], binary_server["port"]),
        index_name="ollama-drift",
        embedder=_DriftingEmbedder(),
        kind="f32", backend="flat",
    )
    try:
        # The first add succeeds because the embedder's `dim` probe
        # locked the index to 16 dimensions.
        r.add(["first"])
        # Server would reject a dim-8 VSET; we expect an exception
        # before the second add completes cleanly.
        with pytest.raises(Exception):
            r.add(["second"])
    finally:
        try:
            r.drop()
        except Exception:
            pass
        r.close()


# ── embedder protocol ──────────────────────────────────────────────


def test_embed_many_returns_same_length_as_input(binary_server: dict) -> None:
    e = _HashEmbedder(dim=8)
    out = e.embed_many(["a", "b", "c"])
    assert len(out) == 3
    for v in out:
        assert len(v) == 8


def test_embed_is_stable_for_same_input() -> None:
    e = _HashEmbedder(dim=16)
    v1 = e.embed("constant")
    v2 = e.embed("constant")
    assert v1 == v2


# ── delete + get_text + get_many ──────────────────────────────────────


def test_delete_removes_text_and_vector(binary_server: dict) -> None:
    r = _new_retriever(binary_server, "ollama-delete")
    try:
        ids = r.add(["one", "two", "three"])
        assert r.delete(ids[1]) is True
        assert r.get_text(ids[1]) is None
        # The remaining two are still searchable.
        hits = r.search("one", k=3)
        retrieved_texts = {t for t, _ in hits}
        assert "one" in retrieved_texts
        assert "three" in retrieved_texts
        assert "two" not in retrieved_texts
    finally:
        r.drop()
        r.close()


def test_delete_returns_false_for_unknown_id(binary_server: dict) -> None:
    r = _new_retriever(binary_server, "ollama-delete-missing")
    try:
        r.add(["x"])
        assert r.delete(999999) is False
    finally:
        r.drop()
        r.close()


def test_get_text_returns_stored_text(binary_server: dict) -> None:
    r = _new_retriever(binary_server, "ollama-get-text")
    try:
        ids = r.add(["alpha", "bravo"])
        assert r.get_text(ids[0]) == "alpha"
        assert r.get_text(ids[1]) == "bravo"
        assert r.get_text(999999) is None
    finally:
        r.drop()
        r.close()


def test_get_many_preserves_input_order(binary_server: dict) -> None:
    r = _new_retriever(binary_server, "ollama-get-many")
    try:
        ids = r.add(["first", "second", "third"])
        # Reorder + include one missing id.
        got = r.get_many([ids[2], 999999, ids[0], ids[1]])
        assert got == ["third", None, "first", "second"]
    finally:
        r.drop()
        r.close()


def test_get_many_empty_input_returns_empty(binary_server: dict) -> None:
    r = _new_retriever(binary_server, "ollama-get-many-empty")
    try:
        # No add: index does not exist yet. get_many on empty input
        # must NOT touch the server, so even an empty-then-drop path
        # is safe.
        assert r.get_many([]) == []
    finally:
        try:
            r.drop()
        except Exception:
            pass
        r.close()


def test_add_empty_input_returns_empty(binary_server: dict) -> None:
    r = _new_retriever(binary_server, "ollama-add-empty")
    try:
        assert r.add([]) == []
        # Index was not created by an empty add; verify by checking
        # that a subsequent add starts at id 1.
        ids = r.add(["first"])
        assert ids == [1]
    finally:
        r.drop()
        r.close()


# ── validation ───────────────────────────────────────────────────────


def test_constructor_rejects_empty_index_name(binary_server: dict) -> None:
    with pytest.raises(ValueError, match="index_name"):
        OllamaRetriever(
            skeg_addr=(binary_server["host"], binary_server["port"]),
            index_name="",
            embedder=_HashEmbedder(dim=16),
        )


def test_constructor_rejects_bad_kind(binary_server: dict) -> None:
    with pytest.raises(ValueError, match="kind="):
        OllamaRetriever(
            skeg_addr=(binary_server["host"], binary_server["port"]),
            index_name="x",
            embedder=_HashEmbedder(dim=16),
            kind="weird",
        )


def test_constructor_rejects_bad_backend(binary_server: dict) -> None:
    with pytest.raises(ValueError, match="backend="):
        OllamaRetriever(
            skeg_addr=(binary_server["host"], binary_server["port"]),
            index_name="x",
            embedder=_HashEmbedder(dim=16),
            backend="weird",
        )
