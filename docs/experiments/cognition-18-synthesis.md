# 18A · Small bilingual realization pilot

This is a generator comparison, **not** the 18A reader evaluation. Never put the
pilot worlds in training, model selection or confirmation splits. Compare two
models on the same ten specifications per language, two in each family. One
batch per model/language, no retries. Alternate model order across languages.
The first four tasks are aligned; the rest use language-specific words and
senses. These are independently prompted realizations, not independent writers.

## Contract

`scripts/s18_synthesis.py` owns the scenarios, question intent, substitutions,
expected answers and output schema. The generator writes only a passage with two
markers and a fixed question. Python swaps the referents and supplies the answer
pair in the matching order. The prompt includes the scenario, not the gold answer
field. Output order is internal metadata: never reveal pair membership, row IDs,
original vs swapped order, answer choices or markers to a reader under test.

A screen checks IDs, marker multiplicity, duplicate passages within a batch,
required surface words, punctuation and equal token multisets after NFC,
case folding and punctuation splitting. Spanish can have an introductory phrase
before the opening question mark. Recheck equivalence with the actual reader
tokenizer before using this technique in an experiment. Equal bags do not exclude
position, voice or frame shortcuts. Text can reverse the intended relation while
passing every mechanical check.

Blind the reviewer to source model and answers. Have them solve both versions
and flag ambiguity, leakage or unnatural phrasing. Compare independently derived
answers with the intended meaning; log exclusions without regenerating. Count
model yield before pooling. For pooled use, deduplicate passage pairs across
models **and** keep variants of the same semantic world together. Review by an
AI agent is not a human audit. Do not promote a generator on a one-batch timing
or use CLI token totals as billed prices.

## Reproduce the procedure

The prompt, schema and deterministic validation need only Python 3.11+. The
optional example generation command uses an authenticated Codex CLI (pilot:
0.177.4); it sends only the synthetic prompt and consumes account quota. Omit
that command to validate a cached response. Model outputs are not guaranteed
repeatable. Use fresh directories and preserve prompts, CLI/model IDs, usage,
wall time, raw replies, hashes and both screen and review decisions locally.

```bash
set -eu
lang=en  # repeat separately for es
model=gpt-5.6-luna  # compare gpt-6-luna on the exact same prompt
out="$PWD/runs/s18-realization/$model-$lang"
mkdir -p "$(dirname "$out")"; mkdir "$out"
uv run --no-sync python -B scripts/s18_synthesis.py "$lang" > "$out/prompt.txt"
uv run --no-sync python -B -c 'import json; from scripts.s18_synthesis import schema; print(json.dumps(schema()))' > "$out/schema.json"
# Optional: one paid/quota-consuming request, from an empty working directory.
work=$(mktemp -d)
(cd "$work" && codex exec --ignore-user-config --ephemeral --skip-git-repo-check \
  -s read-only -m "$model" --output-schema "$out/schema.json" --json \
  -o "$out/response.json" - < "$out/prompt.txt" > "$out/events.jsonl")
uv run --no-sync python -B scripts/s18_synthesis.py "$lang" \
  --response "$out/response.json" > "$out/screen.json"
```

Before scaling, sample a wider range of word orders, entities and referents,
add unchanged-answer and missing/conflict cases and enforce disjoint worlds.
Keep the [public human QA diagnostic](cognition-18-human.md) out of prompts.

For production require both positive-first and negative-first realizations of
the **same** world. For example, pair “in [A], not in [B]” with “not in [B]
but in [A]”, then swap the two locations within each. This gives four cases:
changing referents flips the answer; changing mention order does not. Check the
first/last-location baselines on the four together. Unit tests exercise this
in English and Spanish. Use comparable crossed order/role controls for other
families, and check lexical cues on held-out frames before accepting a bank.
