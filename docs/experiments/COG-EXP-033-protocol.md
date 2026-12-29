# Does final-block post-training improve fresh Python maintenance?

Owner: [COG-EXP-033](../research/record/COG-EXP-033.md)

## Fixed comparison

Use all twelve new [paired issues](../../scripts/ms8_fresh.py) in source order. Neither those prompts nor their answers were included in the [post-training panel](COG-EXP-032-protocol.md). Check distinct identifiers and complete prompts, not a claim about semantic or pretraining exposure. Before generation require starter failure on public tests and reference success on public and combined suites. For each issue also require at least one deliberately flawed solution that passes visible tests but fails the combined suite. Never execute candidate code outside the pinned isolated WASI guest.

Use one Tesla T4 at a time and [the fixed coder loader](../../scripts/ms8_large.py). In order: stock C14, target, random, lora, mask-target, mask-random. Use the [transfer runner](../../scripts/ms8_transfer14.py). Only step-64 bundles with plan and digest matching published training evidence qualify. For mask-only arms recover indices but no learned values; suppress the corresponding original channels and add nothing. The three trained arms have equal numbers of trainable values, not equal inference cost. All are modifications of stock C14, not middle-block swaps. No best-of selection, extra tuning or replacement of prompts. Do not use answers from one configuration as context for another.

## Endpoints

Reuse [the original generation, feedback and grading contract](COG-EXP-030-protocol.md): direct and negative versions of each issue independently, greedy seed 42, 1,024 tokens per answer, batches of four, one category-only repair for an initial public failure. No repair of public successes. Use the same metrics and first-in-source-order anecdote rule. Primary outcome: number of issues passing the full suite under **both** wordings after repair, out of twelve. Report issue-level wins and losses, not independent trials for each wording. Compare target to stock, random, lora and mask-target; compare random to mask-random. Measure formatting errors, caps, public and hidden outcomes, repair eligibility and recovery separately. Compare initial prompt token fingerprints. Report resident and peak allocations, load time and elapsed time including the public checks.

Treat this as exploratory. A higher count than stock, random and LoRA as well as its own mask-only control is necessary to flag target for replication. Ties do not establish improvement. The stock-to-mask drop describes ablation damage; a subsequent gain over mask alone may reflect recovery rather than a net benefit. Neither this small panel nor off-task NLL can establish anatomical localization, general multilingual forgetting or transfer of a particular fact into code.

Allow 90 minutes per configuration including loading, verification and any retries, never past 26 December 2026 15:17 UTC. Do not score incomplete panels. Preserve failures separately. At most three backed-off pre-inference transient retries inside the same budget. Do not repeat completed generations.

## Scope and replay

Only one random selection and one training seed are available. Differences of one or two issues may be fragile. For each planned primary comparison report counts of discordant issues and a descriptive two-sided exact binomial test conditional on the number of discordances (1 if none). Do not interpret unadjusted exploratory tests as confirmatory. The FP32 paths on top of NF4 change the precision mix; equal trainable counts are not equal memory use. No external comparison panel exists for these original tasks. The off-task probes have already been inspected; they cannot independently confirm a mechanism.

Use [the training environment and final checkpoints](COG-EXP-032-protocol.md), plus Wasmtime 51.0.0 and the verified CPython guest. Do not use the pilot checkpoint. For an independent reproduction, use the independently verified step-64 SHA-256 for that reproduction, not a presumed identical archive serialization. Record any differences. Keep raw model text private.

```sh
python -m scripts.ms8_wasi setup
python -m pytest -q tests/test_ms8_fresh.py tests/test_ms8_transfer14.py
python -m scripts.ms8_transfer14 --arm stock > runs/stock.private.jsonl 2> runs/stock.stderr
python -m scripts.ms8_transfer14 --arm target --checkpoint "$TARGET_PATH" --sha "$TARGET_SHA" > runs/target.private.jsonl 2> runs/target.stderr
python -m scripts.ms8_transfer14 --grade runs/target.private.jsonl > runs/target.jsonl
python -m scripts.ms8_transfer14 --score runs/target.jsonl
```

Repeat grading and scoring for each arm. Substitute the corresponding checkpoint for random and lora. Use the target and random checkpoints respectively for mask-target and mask-random. The `TRANSFER` stderr record refers to the actual intervention; the earlier `DEPLOYMENT` record describes the stock model before replacement.
