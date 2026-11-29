# Use Skeg with Ollama

Embed text with [Ollama](https://ollama.com/) and search it with
[Skeg](https://github.com/skegdb/skeg). `OllamaEmbedder` returns vectors
for text. `OllamaRetriever` stores those vectors and their source text
and returns matching text for a query.

## Install

Use Python 3.10 or later, a local Ollama service, and the Skeg 0.8
executable. The adapter accepts Skeg Python SDK 0.2 and 0.3.

If Ollama is stopped, run `ollama serve` in its own terminal. From a new
terminal, install the adapter and download the embedding model.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install skeg-ollama==0.3.0
ollama pull nomic-embed-text
```

See the [Skeg releases](https://github.com/skegdb/skeg/releases) and the
[Ollama model page](https://ollama.com/library/nomic-embed-text).

## Start a local Skeg server

In another terminal, start Skeg with a fresh store and a loopback
listener. The exercise uses a server that allows connections without a
login. The retriever has no login parameter.

```sh
data_dir=$(mktemp -d "${TMPDIR:-/tmp}/skeg-ollama.XXXXXX")
printf 'Example store: %s\n' "$data_dir"
SKEG_SHARDS=1 skeg --data-dir "$data_dir" --addr 127.0.0.1:6379 --protocol resp3
```

If port 6379 is already in use, choose another port and use it in both
the server command and the Python example.

## Index text and search it

In the activated virtual environment, run the following Python example.
The default backend creates a durable disk index. To create an ephemeral
flat index on Skeg 0.8, use `backend="flat"` and install SDK 0.3.

```python
from skeg_ollama import OllamaRetriever

with OllamaRetriever(
    skeg_addr=("127.0.0.1", 6379),
    index_name="help_articles",
    ollama_model="nomic-embed-text",
    kind="tq2",
) as retriever:
    ids = retriever.add([
        "To reset your password, request a recovery link from the sign-in page.",
        "Download your invoices from the billing page.",
    ])
    print("Stored IDs:", ids)
    for text, _score in retriever.search("How do I reset my password?", k=1):
        print(text)
```

A fresh store reports `Stored IDs: [1, 2]`. Look for the password reset
article in the search result. Ranking depends on the model and the
content. To run the exercise again from scratch, start with a new data
directory. Stop Skeg with Ctrl+C before removing the exercise store.

## Use the retriever in an application

- Use the same embedding model and preprocessing for indexing and
  querying. To change either, create a new index and re-embed the corpus.
  The selected vector kind is also fixed when the index is created.
- Use one writer per index. The retriever assigns IDs from a counter
  stored under `next-id:<index_name>`. Separate retrievers can read the
  same counter and assign overlapping IDs.
- Keep the IDs returned by `add()`. Use `get_text(id)` to read a document
  and `delete(id)` to remove its vector and text.
- The adapter writes the vector and the text in separate requests. A
  failed write can leave partial data. Inspect the stored rows and text
  before retrying. Search skips a hit when its corresponding text key is
  absent.
- Closing the retriever releases its connection. `drop()` removes the
  vector index. The document keys and counter remain in Skeg.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Ollama cannot generate an embedding | Check the local service and complete the model download. |
| Skeg refuses a flat index | Use the default disk backend or install SDK 0.3. |
| Skeg refuses the connection or a command | Check the host, port and server access policy. Use the local exercise server for this example. |
| Search returns fewer texts than requested | Check how many vectors were indexed and whether each hit still has its text key. |

## Tests

The tests use a deterministic embedder and start a temporary Skeg server.
Run them with `SKEG_RESP3_BIN` set to the executable under test. Use a
disposable store for any manual test that writes documents.

## License

Apache-2.0. See [LICENSE](../LICENSE).
