# MS5B.1 · Splitting sentences rescued comparisons but broke other reading tasks

**21 December 2026 · Comparison screen passed, retention failed.** [Frozen protocol](../../docs/experiments/cognition-ms5b1.md) · [Paired counts](ms5b1.json) · [Decision 043](../../docs/research/record/COG-J-043.md)

We applied the same frozen 18B encoder either to the whole passage or separately to each period-delimited sentence. We combined all nonblank records, without consulting the question or changing the core. **Do not adopt the wrapper as a shared language component.** This was a test of changing inference, not a new reasoning core or a test of learned segmentation.

## Comparison inputs

Each entry is a range across six cells (two input languages × starts 18001–18003), out of 64 matched pairs per cell. Both members must pass. Joint means complete facts and exact query. Path is a deterministic diagnostic on the predictions, not a model output. Generated scores require both output languages and use direct evidence as the target.

| Change | Joint whole → split | Path whole → split | Generated whole → split |
|---|---|---|---|
| Direct reversal | 64 → 64 | 64 → 64 | 15–52 → 15–52 |
| Independent edit | 0 → 64 | 2–19 → 64 | 17–28 → 26–35 |
| Decisive edge | 0 → 63–64 | 0–9 → 63–64 | 0 → 0 |
| Reconnect endpoints | 0 → 63–64 | 0–4 → 63–64 | 0 → 0 |
| Mixed dimensions | 0 → 63–64 | 1–8 → 63–64 | 0 → 0 |

All 30 cells cleared 52/64 on both segmented measures. All three 63s on each measure were Spanish start 18002. Descriptive 95% Wilson intervals: 0/64 [0, 5.66%], 63/64 [91.67, 99.72%], 64/64 [94.34, 100%]. The installed reader still failed the indirect-pair test even with much better input. This agrees with [MS5A's supplied-structure result](ms5a.md).

## Familiar-task retention

Here the unit is one of 128 familiar synthetic prompts per family, not a pair. Training overlap is possible. Ranges are not differences: the [extract](ms5b1.json) supplies matched losses and gains. At most six net losses were allowed on each measure per cell. **Every input language and start failed retention.** Only transfer roles retained all gated scores across all cells.

| Family | Joint whole → split | Generated whole → split | Split overflow |
|---|---|---|---|
| Location polarity | 86–126 → 0–99 | 98–115 → 43–104 | 0–64 |
| Transfer roles | 124–127 → 126–128 | 113–127 → 114–127 | 0 |
| Activity/location | 124–128 → 0–1 | 126–128 → 0–35 | 0–128 |
| Word sense | 128 → 0–2 | 128 → 50–113 | 0 |
| Clue note | 127–128 → 0 | 127–128 → 48–102 | 0 |
| Day | 128 → 0 | 128 → 22–108 | 0 |
| Action | 128 → 0–1 | 128 → 51–128 | 0 |

For 0/128 and 128/128, descriptive 95% Wilson intervals are [0, 2.91%] and [97.09, 100%]. These are within-cell descriptions, not simultaneous inference over repeated starts and languages.

**Why this matters.** Five of six activity/location cells rejected every segmented passage because more than seven records were predicted. In total 850 segmented calls overflowed, all in activity/location and polarity; no other rejects occurred. Overflow alone cannot explain the losses. In an exploratory inspection of English action prompts, all three segmented encoders emitted four records on every two-fact input. For start 18001 the generated answers nevertheless remained correct on 128/128 while joint recovery fell to 0/128. Record counts come from counting nonzero predicates in the first seven captured records per item. This is consistent with learning a typical number of facts per task, not proof of that mechanism. Filtering to one record per sentence would use an assumption about these templates, not establish faithful extraction.

**Pronouns, exploratory.** Neither arm recovered any complete explicit/pronoun pair. Even the explicit control recovered only 0–2/64 individual graphs with splitting and 0/64 whole. This cannot isolate a pronoun-resolution deficit.

## Audit and replay

Seed 19002, 1,664 bilingual rows, no prior evaluation inputs scored. All three original categorical starts, all four routes, unchanged tensors. One standard Colab CPU session (Intel Xeon 2.20 GHz, two Torch threads; Python 3.13.18, Torch 2.14.1+cpu, tokenizers 0.23.3), 110 s including provisioning, download, verification and release, 76.72 s runner. Summed read calls took 27.33 s whole and 36.09 s split excluding tokenization. No GPU, fitting, retry, incomplete cells or checkpoint change. Reused verified local checkpoint copies from MS5A. Transfer hashes checked in both directions. A local dry run used random weights only. No measured change in displayed Colab balance.

Based on `68780a107e930848f2e23cf3f4645a4846bc1708` plus the [MS5A frozen sources](ms5a.md) and these pre-scoring SHA-256 pins:

```text
acb2ba54b1812a77448e1cce552d3598884aa7200247f44e237fa0b313d33981  docs/experiments/cognition-ms5b1.md
7407538236ba984b0b1de30661fa40805cef6de09caa57cffe7ae218666ea806  scripts/ms5b_worlds.py
705060b67fb8648722f4da9728477d4971bf5f1e36fb6ce20946304a81238fdb  scripts/run_ms5b1.py
```

In `starts[seed].cells[input][family]`, score arrays are `[whole, split, broken, fixed]`. `en`/`es` are generated outputs; their correctness counts matched `both`. `overflow` counts split items, `rejected` counts items by arm, `explicit_pronoun` reports separate joint successes by arm then wording. `seconds` per start is read time by arm. `sha256` pins the retained raw records, not included publicly.

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync pytest -q tests/test_ms5b_worlds.py tests/test_run_ms5b1.py
uv run --no-sync python -B -m scripts.verify_ms5b1 reports/cognition/ms5b1.json
```

These checks regenerate the panel digest and validate counts and decisions, not model predictions. For custodians, append `--details "$OUTPUT" --manifest "$INPUT/manifest.json"` to check all reductions against original returned records. For separately authorized replication only, supply the [same five inputs as MS5A](ms5a.md) and a nonexistent output directory to `uv run --no-sync python -B -m scripts.run_ms5b1 "$INPUT" "$OUTPUT"`. Compare `cells` and decisions, not times. No personal tooling is required; the weights and tokenizer are not distributed here.
