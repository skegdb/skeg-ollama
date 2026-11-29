"""End-to-end retrieval pipeline.

`OllamaRetriever` is the entry point for "I have an Ollama embedding
model and a skeg server, give me a working RAG backend." Behind the
scenes:

1. Each `add(texts)` call embeds via Ollama and stores the result in a
   skeg VINDEX, keyed by a monotonic counter id.
2. Each text is also stored under the KV side at `doc:<index>:<vec_id>`
   so `search()` can return the original strings without a second
   embedding call.
3. `search(query, k)` embeds the query, calls VSEARCH, and joins the
   resulting ids with their stored text via a single `mget` batch.

For a production RAG you typically use the LlamaIndex adapter instead
(`skeg-llamaindex`): it handles chunking, document ids, metadata,
node-level deletes, and integrates with LlamaIndex's query engines.
This retriever is the minimal "two-files-of-code" demo that demonstrates
the wiring against a live Ollama daemon.

## Thread safety

`add()` mutates an in-memory id counter behind a `threading.Lock`, so
concurrent calls from multiple threads produce non-overlapping id
ranges. `search()`, `delete()`, and `get_text()` are also lock-protected
to prevent torn reads against the underlying single-connection
`RespClient`. Cross-process / multi-retriever concurrency on the same
VINDEX is NOT safe: two retrievers seeded from the same persisted
counter will collide. Use distinct `index_name` per writer.

## Atomicity

A single `add(text)` call issues `vset` + `set` (two writes). They are
not atomic; a network failure between them leaves a vector in the
VINDEX with no KV-side text, which `search()` then skips silently. For
bulk inserts of large corpora prefer building the index offline with
`skeg-cli build`.
"""

from __future__ import annotations

import struct
import threading
from inspect import signature
from typing import Iterable, Sequence

from skeg import RespClient
from skeg.errors import ServerError

from .embedder import Embedder, OllamaEmbedder

# Whitelisted VINDEX configuration. The server validates too; checking
# client-side gives a fast, clear error.
_ALLOWED_KINDS = frozenset({"f32", "int8", "binary", "tq1", "tq2", "tq4"})
#: Taken when the caller does not name a kind. Matches the server's own
#: default: recall close to f32 at a fraction of the RAM.
DEFAULT_KIND = "tq2"
_ALLOWED_BACKENDS = frozenset({"flat", "disk", "disk_vamana"})

# Counter key prefix; per-index so two retrievers on the same server
# with different index names do not share counter state.
_COUNTER_PREFIX = b"next-id:"
_DOC_PREFIX = b"doc:"


def _doc_key(index_name: str, vec_id: int) -> bytes:
    """Key for the text blob.

    Includes `index_name` in the prefix so two retrievers pointed at
    the same skeg server with different index names do not overwrite
    each other's documents at the KV layer.
    """
    return _DOC_PREFIX + index_name.encode("utf-8") + b":" + struct.pack("<Q", vec_id)


def _counter_key(index_name: str) -> bytes:
    return _COUNTER_PREFIX + index_name.encode("utf-8")


class OllamaRetriever:
    """Embed + store + search loop over Ollama and skeg.

    Resource ownership

    - The retriever owns its `RespClient`. Close it via `.close()` or
      use the context manager protocol.
    - The retriever owns the named VINDEX in skeg. `drop()` removes
      the VINDEX (the counter key is preserved for forensics).
    - `_next_id` is in-memory; the constructor seeds it from the KV
      side at first use (`next-id:<index_name>`), so restarting the
      process picks up where we left off.
    """

    def __init__(
        self,
        skeg_addr: tuple[str, int] = ("127.0.0.1", 6379),
        index_name: str = "ollama-notes",
        ollama_model: str = "nomic-embed-text",
        embedder: Embedder | None = None,
        kind: str = DEFAULT_KIND,
        backend: str = "disk",
    ) -> None:
        if not index_name:
            raise ValueError("index_name must not be empty")
        if kind not in _ALLOWED_KINDS:
            raise ValueError(f"kind={kind!r} not in {sorted(_ALLOWED_KINDS)}")
        if backend not in _ALLOWED_BACKENDS:
            raise ValueError(f"backend={backend!r} not in {sorted(_ALLOWED_BACKENDS)}")

        self.index_name = index_name
        self._kind = kind
        self._backend = backend
        self._lock = threading.Lock()
        self._next_id: int | None = None

        client = RespClient.connect(*skeg_addr)
        try:
            self.embedder: Embedder = embedder or OllamaEmbedder(model=ollama_model)
        except BaseException:
            # Embedder construction (Ollama daemon down, bad model, etc.)
            # must not leave the TCP connection open.
            client.close()
            raise
        self.client = client

    def __enter__(self) -> "OllamaRetriever":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Idempotent close of the underlying `RespClient`."""
        self.client.close()

    # ── private ──────────────────────────────────────────────────────

    def _ensure_index(self) -> None:
        """Create the VINDEX on first use if missing, and seed the
        counter from KV. Holds the lock so concurrent first-callers
        do not race on initialisation."""
        if self._next_id is not None:
            return
        with self._lock:
            if self._next_id is not None:  # double-checked
                return
            dim = self.embedder.dim
            create = self.client.vindex_create
            options = (
                {"persistence": "ephemeral"}
                if self._backend == "flat"
                and "persistence" in signature(create).parameters
                else {}
            )
            try:
                create(
                    self.index_name,
                    dim,
                    kind=self._kind,
                    backend=self._backend,
                    **options,
                )
            except ServerError as e:
                # Treat "already exists" as success; the index is
                # there from a previous run. Anything else (auth,
                # dim mismatch against an existing index) propagates.
                if "exists" not in str(e).lower():
                    raise
            raw = self.client.get(_counter_key(self.index_name))
            self._next_id = int(raw.decode("ascii")) if raw else 1

    # ── public ───────────────────────────────────────────────────────

    def add(self, texts: Iterable[str]) -> list[int]:
        """Embed and store each text. Returns the assigned vec_ids in
        input order. Empty input returns `[]` without a server round-
        trip.

        Per-text cost: one embed + one VSET + one SET. The three are
        issued under the retriever's lock, so concurrent threads see
        non-interleaving id ranges. They are NOT atomic across the
        wire: a failure between VSET and SET leaves an unindexed
        text-less vector that `search()` later skips."""
        texts = list(texts)
        if not texts:
            return []
        self._ensure_index()
        assert self._next_id is not None
        ids: list[int] = []
        with self._lock:
            for text in texts:
                vec = self.embedder.embed(text)
                vec_id = self._next_id
                self._next_id += 1
                self.client.vset(self.index_name, vec_id, vec)
                self.client.set(_doc_key(self.index_name, vec_id), text.encode("utf-8"))
                ids.append(vec_id)
            self.client.set(
                _counter_key(self.index_name),
                str(self._next_id).encode("ascii"),
            )
        return ids

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """Embed `query` and return up to `k` (text, score) pairs.

        Two TCP round-trips: one VSEARCH plus one batched `mget` for
        the reverse text lookup. Hits whose KV mapping was dropped
        (half-deleted rows) are skipped silently."""
        self._ensure_index()
        vec = self.embedder.embed(query)
        with self._lock:
            hits = self.client.vsearch(self.index_name, vec, k=k)
            if not hits:
                return []
            keys = [_doc_key(self.index_name, h.id) for h in hits]
            raws = self.client.mget(keys)
        out: list[tuple[str, float]] = []
        for hit, raw in zip(hits, raws):
            if raw is None:
                continue
            out.append((raw.decode("utf-8"), hit.score))
        return out

    def delete(self, vec_id: int) -> bool:
        """Tombstone a single document by its vec_id.

        Returns True iff the vector existed in the VINDEX. The KV
        text mapping is dropped unconditionally; a stale text key
        without a matching vector is harmless (search never sees it).
        """
        self._ensure_index()
        with self._lock:
            # RESP3 VDEL answers with a count (0 or 1) because the wire type
            # is an integer; this method promises a bool.
            existed = bool(self.client.vdel(self.index_name, vec_id))
            self.client.delete(_doc_key(self.index_name, vec_id))
        return existed

    def get_text(self, vec_id: int) -> str | None:
        """Return the stored text for `vec_id`, or `None` if absent.
        Useful when the caller has retained ids from a previous
        `add()` call and wants to redisplay the original text."""
        self._ensure_index()
        with self._lock:
            raw = self.client.get(_doc_key(self.index_name, vec_id))
        if raw is None:
            return None
        return raw.decode("utf-8")

    def get_many(self, vec_ids: Sequence[int]) -> list[str | None]:
        """Batch variant of `get_text`. One round-trip via `mget`,
        result order matches `vec_ids`. Missing ids yield `None`."""
        if not vec_ids:
            return []
        self._ensure_index()
        keys = [_doc_key(self.index_name, i) for i in vec_ids]
        with self._lock:
            raws = self.client.mget(keys)
        return [raw.decode("utf-8") if raw else None for raw in raws]

    def drop(self) -> None:
        """Remove the underlying VINDEX. The counter key under
        `next-id:<index_name>` is left for forensics; recreate the
        retriever with the same name to continue the counter, or
        delete the key manually to reset it."""
        with self._lock:
            self.client.vindex_drop(self.index_name)
