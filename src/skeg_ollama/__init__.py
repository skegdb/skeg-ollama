"""Ollama embedding + retrieval pipeline backed by skeg.

Two helpers:

- `OllamaEmbedder`: thin wrapper around `ollama.embeddings` that
  exposes a synchronous `embed(text)` returning `list[float]`.
- `OllamaRetriever`: end-to-end "embed + VSET + VSEARCH" loop.
  Given a corpus of strings, embeds each, stores the embedding +
  text in skeg, and answers nearest-neighbour queries by re-embedding
  the query and calling VSEARCH.

Quick start:

    from skeg_ollama import OllamaRetriever
    r = OllamaRetriever(
        skeg_addr=("127.0.0.1", 6379),
        index_name="notes",
        ollama_model="nomic-embed-text",
    )
    r.add(["sky is blue", "grass is green", "cat is fluffy"])
    print(r.search("what colour is the sky?", k=2))
    # [("sky is blue", 0.81), ("grass is green", 0.12)]

Requires a running Ollama daemon (`ollama serve`) for the default
`OllamaEmbedder`. Tests use a deterministic hash embedder so the
suite runs without Ollama installed.
"""

from __future__ import annotations

from .embedder import OllamaEmbedder
from .retriever import OllamaRetriever

__all__ = ["OllamaEmbedder", "OllamaRetriever"]
__version__ = "0.2.0"
