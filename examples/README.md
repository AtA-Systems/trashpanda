# Build a Wikipedia assistant on a CPU

Two notebooks run locally or in Google Colab. Neither needs a GPU, Drive mount, GitHub or Hugging Face login, or API key. [MS7 models](https://huggingface.co/trashpanda-ata/ms7-wiki-core) · [MS7 dataset](https://huggingface.co/datasets/trashpanda-ata/ms7-wiki-data).

1. [Train a decision core](01_train_wiki_core.ipynb). Construct four kinds of supervision for a fictional courier service, train a 4.99M-parameter WikiCore, compare before/after behavior and verify SDK checkpoint restoration. This tiny example is not Wikipedia training.
2. [Build the assistant](02_wiki_assistant.ipynb). Build a seven-article SQLite index from pinned Wikipedia revisions, run MiniLM, inspect search calls and quote offsets, remove evidence and compare BM25 with the public TinyBERT policy, a released MS7 specialist and optionally the checkpoint from step 1. It uses a **local snapshot**, not the live API.

**Open in Colab:** [Train a core](https://colab.research.google.com/github/AtA-Systems/trashpanda/blob/beac376fd10959b53b47c651a4fee91f1aa54d7a/examples/01_train_wiki_core.ipynb) · [Run the assistant](https://colab.research.google.com/github/AtA-Systems/trashpanda/blob/beac376fd10959b53b47c651a4fee91f1aa54d7a/examples/02_wiki_assistant.ipynb)

Choose **Runtime → Run all** on CPU. Each notebook fetches [the pinned source](https://github.com/AtA-Systems/trashpanda/tree/74b3013a5d95eacb91fd97f6d973bd9ca9831608) with Git and downloads its own public inputs. No ZIP or checkpoint upload is required. The assistant works on its own. It loads the pinned SafeTensors release, defaulting to `pre11`; set `arm` to `scratch11` or `scratch23` for the other starts. To compare your own toy core across runtimes, transfer only `wiki-demo.pt`. Allow about 235 MB for data and models in addition to the Git checkout and packages. Hash failures stop setup rather than using changed weights or source text. See [source credits](wiki-demo-sources.json) and the in-notebook attribution links.

## Swap a reader without changing the citation application

Ask about a supplied English passage and get an exact quote linked to its source. Select **MiniLM** for a compact joint reader that can decline. Select **DensePhrases** for repeated questions about one passage: it reuses the passage representation, but always proposes a span. Neither checks whether its answer is true. Both use the same consumer; the choice is not a change to the latent `Slots` runtime.

```python
from trashpanda.cognition.reader_models import load_reader
from trashpanda.cognition.readers import Source, cite

reader = load_reader('minilm', 'models')  # or 'densephrases'
print('Can decline:', reader.supports_no_answer)
source = Source('demo', 'https://example.org/notice', 'The gallery opened in 2019.')
print(cite(reader, source, 'When did the gallery open?'))
```

A quote has `text` and a `citation` with source ID, URL, SHA-256 of the original UTF-8 passage, and `[start, end)` Python string offsets. Use `source.passage[start:end]` — **not byte indexing or a search for the first matching string**. A refusal is `{"status":"no_answer","message":"No answer returned"}`. Exceptions, overlong inputs and invalid citations are errors, not refusals. The application never fetches the URL.

## Prepare local inputs

Run from a clean checkout. Use Python 3.12 and the project dependencies (`uv sync --extra test`); use `uv run` in place of `python` below if the environment is not activated. The example was checked on Linux CPU with Torch 2.15.0 and Transformers 5.27.0. DensePhrases needs a Torch release with `mmap` and `assign` support (2.1+). Keep checkpoints outside Git. The application reads only the named files and verifies their SHA-256 before loading. No model repository code is executed.

If the files are not already available, obtain them from the pinned public releases subject to their terms. With the Hugging Face `hf` CLI installed, these are the only network steps:

```sh
export MODELS="$PWD/runs/reader-models"
hf download deepset/minilm-uncased-squad2 --revision 934656cdda79824eabf503ed56e15c01ddbdbe3f --local-dir "$MODELS/minilm" config.json vocab.txt model.safetensors
hf download princeton-nlp/densephrases-multi --revision e842d544599752023df27be816b5f4e6e8d1263e --local-dir "$MODELS/densephrases" config.json pytorch_model.bin
hf download SpanBERT/spanbert-base-cased --revision b436fe68816aa04256692ce7e27711bf6be15513 --local-dir "$MODELS/densephrases" vocab.txt
```

## Run the throwaway example

[reader-swap.json](reader-swap.json) contains invented text, not research evidence. Each object has `source_id`, `url`, `passage`, and an ordered `questions` list. Use unique source IDs. The A → B → A sequence checks that repeated text is cited against the current source. The repeated year in A tests selection of its second occurrence after Unicode text.

```sh
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=runs/reader-demo  # use a new directory for each comparison
for reader in minilm densephrases; do
  python -m scripts.ms6_s2k run examples/reader-swap.json --models "$MODELS" --reader "$reader" --output "$out"
  python -m scripts.ms6_s2k replay examples/reader-swap.json "$out/$reader.jsonl"
done
```

Each run is a separate process. The first receipt line identifies the reader, code, settings, inputs and loading cost. Each following request records its native response, rendered output, inference time and cached tensor bytes. The footer records completion and process peak memory (`ru_maxrss`, KiB on Linux). Keep receipts private if their quotes are private. A failed run is not a complete receipt; preserve it and use a fresh output directory rather than overwriting evidence. Replay needs the same source and request files, not model weights. It checks deterministic rendering and identity, **not** the truth of the answer or cryptographic authenticity of the log.

For the real-adapter fixture tests, set `TRASHPANDA_READER_MODELS="$MODELS"` and run `python -m pytest -q -m acceptance tests/test_cognition_readers.py`. Regular unit tests use no weights.

## Separate evaluation path

The [S2K protocol](../docs/experiments/COG-EXP-020S2K-protocol.md) describes a proposed 12-document panel. The demo is not that panel. Place questions in shared, second, paraphrase, unsupported order. Review and lock the key separately before scoring; **never pass it to the readers**. Its `requests` field is the SHA-256 of the exact request file bytes. Each entry under `answers` is keyed by source ID, with a pair ID, shared answer kind (`name`, `date`, `quantity`), and four lists of acceptable code-point ranges. For example, one illustrative entry is:

```json
{"pair":"notice-pair-1","kind":"date","ranges":[[[31,35]],[[70,78]],[[31,35]],[]]}
```

Only after both receipts are complete, `python -m scripts.ms6_s2k compare requests.json --output "$out" --key key.json` checks the panel shape, replays each reader and reports separate counts and per-source traces. It does not select a winner or impose an accuracy threshold. Source rights, novelty, accepted ranges, budget and semantic review remain the experimenter's responsibility.
