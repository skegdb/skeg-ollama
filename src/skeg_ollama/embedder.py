"""Thin wrapper over ollama.embeddings.

Centralises the "give me a vector for this string" call. Kept as its
own class so callers can swap in a mock for tests without touching the
Ollama daemon.
"""
from __future__ import annotations

from typing import Iterable, Protocol


class Embedder(Protocol):
    """Minimal protocol every embedding source must satisfy.

    The Ollama implementation is the default; tests can drop a deterministic
    mock that satisfies the same interface.
    """

    def embed(self, text: str) -> list[float]: ...

    def embed_many(self, texts: Iterable[str]) -> list[list[float]]: ...

    @property
    def dim(self) -> int: ...


class OllamaEmbedder:
    """Ollama-backed embedder.

    Pass `host="http://localhost:11434"` to override the default Ollama
    socket. `dim` is determined lazily on the first call by inspecting
    the returned vector length.
    """

    def __init__(self, model: str = "nomic-embed-text", host: str | None = None
                 ) -> None:
        self.model = model
        self._dim: int | None = None
        self._client = self._make_client(host)

    @staticmethod
    def _make_client(host: str | None):
        import ollama
        if host is None:
            return ollama
        return ollama.Client(host=host)

    @property
    def dim(self) -> int:
        if self._dim is None:
            # Sample a single throwaway embedding to learn the dim.
            # We pay the cost once per process.
            v = self.embed("dim-probe")
            self._dim = len(v)
        return self._dim

    def embed(self, text: str) -> list[float]:
        response = self._client.embeddings(model=self.model, prompt=text)
        # response is typically a dict with "embedding" key in older
        # ollama-python; newer versions return an `EmbeddingsResponse`
        # object with `.embedding`. Handle both.
        embedding = response.get("embedding") if isinstance(response, dict) else None
        if embedding is None:
            embedding = getattr(response, "embedding", None)
        if embedding is None:
            raise RuntimeError(f"unexpected ollama response shape: {response!r}")
        if self._dim is None:
            self._dim = len(embedding)
        elif len(embedding) != self._dim:
            raise RuntimeError(
                f"embedding dim drift: got {len(embedding)}, expected {self._dim}"
            )
        return list(embedding)

    def embed_many(self, texts: Iterable[str]) -> list[list[float]]:
        # No batch API in ollama-python yet; we call sequentially. This
        # is the right shape for the public surface even if we later
        # plug in a batched native call.
        return [self.embed(t) for t in texts]
