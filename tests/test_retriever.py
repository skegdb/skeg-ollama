"""OllamaRetriever tests using a deterministic mock embedder.

We don't talk to a real Ollama daemon here. The mock implements the
Embedder protocol with a tiny hash-based vector that produces stable,
distinguishable outputs - enough to verify the wiring end-to-end.
"""

from __future__ import annotations

import hashlib

import pytest

from skeg_ollama import OllamaRetriever
from skeg_ollama.embedder import Embedder


class _HashEmbedder(Embedder):
    """Deterministic faux-embedder. Maps each character to a coordinate
    via SHA-256 mod 256, then L2-normalises. Enough variation across
    short strings to make near-neighbour queries distinguishable."""

    def __init__(self, dim: int = 16) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        # Take the first `dim` bytes as raw coordinates, recentre and L2-norm.
        raw = [(b - 128) / 128.0 for b in h[: self._dim]]
        norm = sum(x * x for x in raw) ** 0.5
        return [x / norm for x in raw] if norm > 0 else raw

    def embed_many(self, texts):
        return [self.embed(t) for t in texts]


@pytest.fixture
def retriever(resp_server: dict) -> OllamaRetriever:
    r = OllamaRetriever(
        skeg_addr=(resp_server["host"], resp_server["port"]),
        index_name="ollama-test",
        embedder=_HashEmbedder(dim=16),
        kind="f32",
        backend="flat",
    )
    yield r
    try:
        r.drop()
    finally:
        r.close()


def test_add_returns_monotonic_ids(retriever: OllamaRetriever) -> None:
    ids = retriever.add(["alpha", "beta", "gamma"])
    assert ids == [1, 2, 3]


def test_default_creates_a_durable_index(resp_server: dict) -> None:
    with OllamaRetriever(
        skeg_addr=(resp_server["host"], resp_server["port"]),
        index_name="ollama-default-disk",
        embedder=_HashEmbedder(),
    ) as retriever:
        retriever.add(["alpha"])
        entry = next(
            row
            for row in retriever.client.vindex_list()
            if row["name"] == retriever.index_name
        )
        assert entry["backend"] == "disk"


def test_search_self_returns_top_hit(retriever: OllamaRetriever) -> None:
    retriever.add(["sky is blue", "grass is green", "cat is fluffy"])
    hits = retriever.search("sky is blue", k=1)
    assert len(hits) == 1
    text, score = hits[0]
    assert text == "sky is blue"
    assert score > 0.99


def test_search_returns_k_items(retriever: OllamaRetriever) -> None:
    retriever.add(["a", "b", "c", "d", "e"])
    hits = retriever.search("a", k=3)
    assert len(hits) == 3
    # Higher score = closer match; results are descending.
    for a, b in zip(hits, hits[1:]):
        assert a[1] >= b[1] - 1e-6


def test_counter_survives_close_and_reopen(resp_server: dict) -> None:
    embedder = _HashEmbedder(dim=16)
    # First retriever inserts 2 texts.
    r1 = OllamaRetriever(
        skeg_addr=(resp_server["host"], resp_server["port"]),
        index_name="ollama-persist",
        embedder=embedder,
        kind="f32",
        backend="flat",
    )
    r1.add(["one", "two"])
    r1.close()
    # A fresh retriever pointed at the same index should pick up at id=3.
    r2 = OllamaRetriever(
        skeg_addr=(resp_server["host"], resp_server["port"]),
        index_name="ollama-persist",
        embedder=embedder,
        kind="f32",
        backend="flat",
    )
    new_ids = r2.add(["three"])
    assert new_ids == [3]
    r2.drop()
    r2.close()


@pytest.mark.parametrize("kind", ["tq1", "tq2", "tq4"])
def test_turboquant_tiers_round_trip(resp_server: dict, kind: str) -> None:
    """The TurboQuant tiers are why the retriever speaks RESP3: native v1
    cannot name them, because its kind byte 3 means PQ."""
    r = OllamaRetriever(
        skeg_addr=(resp_server["host"], resp_server["port"]),
        index_name=f"ollama-tq-{kind}",
        embedder=_HashEmbedder(dim=16),
        kind=kind,
        backend="disk",
    )
    try:
        r.add(["alpha", "beta", "gamma"])
        hits = r.search("alpha", k=2)
        assert hits, f"{kind}: search returned nothing"
        assert hits[0][0] == "alpha", f"{kind}: exact match is not the top hit"
    finally:
        try:
            r.drop()
        finally:
            r.close()


def test_default_kind_is_tq2(resp_server: dict) -> None:
    """Omitting `kind` takes the server's default tier rather than int8."""
    r = OllamaRetriever(
        skeg_addr=(resp_server["host"], resp_server["port"]),
        index_name="ollama-default-kind",
        embedder=_HashEmbedder(dim=16),
        backend="flat",
    )
    try:
        r.add(["alpha"])  # forces index creation
        row = next(x for x in r.client.vindex_list() if x["name"] == r.index_name)
        assert row["kind"] == "tq2"
    finally:
        try:
            r.drop()
        finally:
            r.close()
