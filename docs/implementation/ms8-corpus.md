# Building the larger MS8 Python dataset

This is a data preparation recipe, not a model experiment or authorization to train. It produces separate training and development JSONL files. Use only `verified/` for subsequent training. Do not put the raw or derived examples in Git. Pin the final manifest before comparing models.

## Attribution and purpose

Derived from [NVIDIA OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct/tree/8f3ba5bafe4d6e8db46082cf7ae6741bc370604d), NVIDIA Corporation, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: select six shards, filter examples and tests, deduplicate, extract one code block, add an entry-point and output instruction, group into splits and check solutions in isolated Python. Preserve this attribution, the source link and changes with any copy. This is not an NVIDIA evaluation or endorsement.

The source is synthetic. This dataset broadens Python function training, not repository maintenance. It does not by itself provide realistic multi-file debugging or review traces. The existing small two-file fixtures remain separate. Do not multiply the stated dataset size by including alternate wording, mutants, multiple assertions or epochs.

## CPU reproduction

Use Python 3.13 from the repository root with a fresh ignored directory. Shard and tokenizer hashes are pinned in the builders. The first command fetches the pinned HumanEval source only to construct exclusions; no benchmark solutions are included as lessons. A local tokenizer file at the expected path is accepted only if the digest matches. Storage capacity must accommodate the source shards and derivatives. The two guest workers below use separate CPU processes; neither needs a GPU.

```bash
set -euo pipefail
umask 077
d=prepared/ms8-large
uv run --no-project --with pyarrow==27.0.0 python -m scripts.ms8_corpus "$d"
uv run --no-project --with tokenizers==0.22.2 python -m scripts.ms8_curriculum_large "$d" select
python -m scripts.ms8_wasi setup
uv run --no-project --with wasmtime==51.0.0 python -m scripts.ms8_curriculum_large "$d" audit --worker 0 &
p0=$!
uv run --no-project --with wasmtime==51.0.0 python -m scripts.ms8_curriculum_large "$d" audit --worker 1 &
p1=$!
wait "$p0"
wait "$p1"
python -m scripts.ms8_curriculum_large "$d" publish
python -m scripts.ms8_corpus_verify "$d"
```

The [read-only verifier](../../scripts/ms8_corpus_verify.py) checks one-to-one coverage of the two guest logs, reconstructs each retained record and compares it with the exported bytes. It independently checks every cross-split pair sharing at least one four-word fragment without using the builder’s prefix optimization. It rejects exact ID, normalized name, description, solution or structural overlap between splits and reports the highest prompt similarity. It never runs candidate source.

Only an interrupted audit may resume against the same `candidates.jsonl`, worker count and runtime. Do not launch duplicate workers. The optional `preview` command creates `upstream-tested/` using only source attestations, not independent execution. Keep it separate. The `publish` command is local: no upload. It requires outcomes for all candidate hashes, excludes anything other than `pass`, and refuses fewer than 10,000 training tasks or 400 development tasks. The output `verified/manifest.json` records split SHA-256 digests, example and check counts, domain mix, and separate user and assistant token totals before adding chat wrappers or EOS. Never feed `tests`, IDs or provenance to the model. Use `user` and `assistant` only. Keep development examples out of gradient updates and reserve independent benchmarks for execution evaluation.

## Selection and limitations

- [First pass](../../scripts/ms8_corpus.py): require a full source test pass, one fenced Python answer with one top-level function, restricted imports, and at least five distinct direct call assertions. No native execution. Remove exact normalized prompts, repeated opening 32-word fragments and matching simplified solution syntax trees. Keep at most three examples per normalized entry name. Original IDs identify upstream records.
- Compare against HumanEval, the original, fresh, dose and holdout maintenance cases, 032 fixtures and the 24 single-function repair cases. Exclude normalized entry names, shared ten-word fragments of descriptions, and matching simplified solution trees. These filters do not rule out semantic overlap or pretraining exposure.
- [Second pass](../../scripts/ms8_curriculum_large.py): limit user plus assistant content to 960 Qwen tokenizer tokens and assistant answers to 30–512. Reject high-overlap prompts using four-word shingle sets at Jaccard 0.70, in deterministic hashed ID order. Group by normalized entry name for a roughly 95:5 train/dev split. Distinct tasks can still share algorithms and templates; this is not a count of independent skills.
- Each retained candidate must subsequently pass its own supplied checks together in a fresh [WASI guest](../../scripts/ms8_wasi.py), with no native fallback. The checks are inherited, not independent oracles. Passing them does not certify the specification or cover every edge case. Untrusted answers and checks share an interpreter inside the guest. Never run candidate source directly on a host. Do not treat a runtime failure as proof of bad logic.
