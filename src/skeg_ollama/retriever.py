"""End-to-end retrieval pipeline.

`OllamaRetriever` is the convenience entry point for "I have an
Ollama embedding model and a skeg server, give me a working RAG
backend." Behind the scenes:

1. Each `add(texts)` call embeds via Ollama and stores the result in
   a skeg VINDEX, keyed by a monotonic counter id.
2. Each text is also stored under the KV side at `doc:{vec_id}` so
   `search()` can return the original strings without a second
   embedding call.
3. `search(query, k)` embeds the query, calls VSEARCH, and joins the
   resulting ids with their stored text.

For a production RAG you'd typically use the LlamaIndex adapter
instead - it handles chunking, document IDs, metadata, async, etc.
This retriever is the minimal "two-files-of-code" demo for a
quickstart README.
"""
from __future__ import annotations

import struct
from typing import Iterable, Sequence

from skeg import BinaryClient

from .embedder import Embedder, OllamaEmbedder


def _doc_key(index_name: str, vec_id: int) -> bytes:
    """Key for the text + metadata blob.

    Includes `index_name` in the prefix so two retrievers pointed at
    the same skeg server with different index names do not overwrite
    each other's documents at the KV layer.
    """
    return b"doc:" + index_name.encode("utf-8") + b":" + struct.pack("<Q", vec_id)


class OllamaRetriever:
    """Embed + store + search loop.

    Resource ownership:
    - The retriever owns its `BinaryClient`. Close it via `.close()` or
      use the context manager protocol.
    - The retriever owns the named VINDEX in skeg. `drop()` removes it.
    - `_next_id` is in-memory; restarting the process resets the
      counter. Persistence is delegated to skeg's KV side: at startup
      we look up `next-id:{index_name}` and use that as the seed.
    """

    def __init__(
        self,
        skeg_addr: tuple[str, int] = ("127.0.0.1", 7379),
        index_name: str = "ollama-notes",
        ollama_model: str = "nomic-embed-text",
        embedder: Embedder | None = None,
        kind: str = "int8",
        backend: str = "flat",
    ) -> None:
        self.index_name = index_name
        self.client = BinaryClient.connect(*skeg_addr)
        self.embedder: Embedder = embedder or OllamaEmbedder(model=ollama_model)
        self._kind = kind
        self._backend = backend
        self._next_id: int | None = None  # set lazily once dim is known

    def __enter__(self) -> "OllamaRetriever":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self.client.close()

    def _ensure_index(self) -> None:
        if self._next_id is not None:
            return
        dim = self.embedder.dim
        try:
            self.client.vindex_create(self.index_name, dim,
                                       kind=self._kind, backend=self._backend)
        except Exception:
            # Index already exists from a previous run; that's fine.
            pass
        # Seed the counter from KV; absent key means start at 1.
        seed_key = self._counter_key()
        raw = self.client.get(seed_key)
        self._next_id = int(raw.decode("ascii")) if raw else 1

    def _counter_key(self) -> bytes:
        return b"next-id:" + self.index_name.encode("utf-8")

    def add(self, texts: Iterable[str]) -> list[int]:
        """Embed and store each text. Returns the assigned vec_ids."""
        self._ensure_index()
        assert self._next_id is not None
        ids: list[int] = []
        for text in texts:
            vec = self.embedder.embed(text)
            vec_id = self._next_id
            self._next_id += 1
            self.client.vset(self.index_name, vec_id, vec)
            self.client.set(_doc_key(self.index_name, vec_id),
                            text.encode("utf-8"))
            ids.append(vec_id)
        # Persist the counter so a restart picks up where we left off.
        self.client.set(self._counter_key(),
                        str(self._next_id).encode("ascii"))
        return ids

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """Embed `query` and return up to `k` (text, score) pairs."""
        self._ensure_index()
        vec = self.embedder.embed(query)
        hits = self.client.vsearch(self.index_name, vec, k=k)
        out: list[tuple[str, float]] = []
        for h in hits:
            raw = self.client.get(_doc_key(self.index_name, h.id))
            if raw is None:
                # Vector exists but its text was dropped (partial delete).
                continue
            out.append((raw.decode("utf-8"), h.score))
        return out

    def drop(self) -> None:
        """Remove the underlying VINDEX. Counter key is left for forensics."""
        self.client.vindex_drop(self.index_name)
