# skeg-ollama

Ollama-backed embedding + retrieval pipeline using [skeg](https://github.com/skegdb/skeg).
Two helpers: `OllamaEmbedder` (thin embeddings wrapper) and
`OllamaRetriever` (end-to-end embed + store + search).

**Status: alpha, pre-release.** Not yet on PyPI. Designed as a
two-files-of-code demo for "I have Ollama running, give me a vector DB
that doesn't eat my LLM's RAM."

## Install

```sh
# 1. skeg-py (this monorepo)
cd adapters/python && pip install -e .

# 2. skeg-ollama
cd ../ollama && pip install -e '.[test]'

# 3. ollama-python (pulled in automatically by pip)
```

You also need:

- A running Ollama daemon: `ollama serve`
- An embedding model pulled: `ollama pull nomic-embed-text`
- A running skeg-server: `cargo run --release -p skeg-server -- --data-dir ./data`

## Usage

```python
from skeg_ollama import OllamaRetriever

with OllamaRetriever(
    skeg_addr=("127.0.0.1", 7379),
    index_name="my-notes",
    ollama_model="nomic-embed-text",
) as r:
    r.add([
        "the sky is blue",
        "grass is green",
        "cats are fluffy",
    ])
    for text, score in r.search("what colour is the sky?", k=2):
        print(f"  {score:.3f}  {text}")
```

Output (roughly):

```text
  0.812  the sky is blue
  0.124  grass is green
```

## Persistence

The retriever's vec_id counter is persisted under the skeg KV side at
`next-id:{index_name}`, so restarting the process keeps the numbering
monotonic. The VINDEX itself is persisted via skeg's normal disk path
(`vindex-<name>/` directory).

## When to use this vs skeg-llamaindex

- Use **skeg-ollama** when you want a tiny, transparent retrieval loop
  with full control: 200 lines of code top to bottom, no framework.
- Use **skeg-llamaindex** when you want LlamaIndex's full surface:
  document chunking, metadata filters, query engines, response synthesis.

## Test-suite safety

The pytest suite spawns its own skeg-server fixture. Tests create
VINDEX entries with names like `ollama-test`, `ollama-batch-...`,
`ollama-empty` etc., and drop them at the end. The counter key
`next-id:<index_name>` is left as forensic data after each test
drop. If you ever override the fixture to hit an external server,
expect those names to collide. The fixture is the safe default.

## License

Apache-2.0.
