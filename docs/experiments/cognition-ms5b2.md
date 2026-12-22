# MS5B.2 · Does exposure to connected premises help frozen-language reuse?

**21 December 2026 · COG-RQ-019 · One authorized B+C comparison.** Freeze before fitting. [MS5B.1 decision](../research/record/COG-J-043.md) · [Retrospective diagnostic](../../reports/cognition/ms5b1-audit.md). This tests the language side, not a learned transitive operation. Do not fit or change any core, decoder, tokenizer or adapter. No automatic allocation or retries.

## Intervention

Start fresh encoders at the original 18B initialization for each seed (18001–18003) and language (EN, ES), paired exactly between B and C. Keep the [grounded-v2](cognition-18b.md) manifest, vocabulary, schema, 96-wide two-layer model, query pathway and unchanged 14 of 16 scenarios in each batch. Replace the two single comparisons only. The other seven families retain original exposure. No old evaluation inputs for training or scoring. Synthetic repository materials only.

[Generator](../../scripts/ms5b2_data.py) seed 19003, steps 0–4999. Cycle one through four assertions (2,500 passages each), age/weight dimensions, inverse wording, shared and disjoint people, shuffled order and distractors. On 2,134 of 10,000 passages flip the arguments of one relation to turn a fork/collider in C into a directed two-hop chain in B. Normalize inverse predicates for structural checks. No same-dimension directed path of length two in C. Identical questions, token multisets, predicate sequences and counts. The [preparer](../../scripts/ms5b2_prepare.py) supplies only text IDs and eight direct records (seven fact positions plus query); no answers, transitive closure or gradients between components. Matched B−C estimates the effect of this *replacement*, not chain presence independent of orientation/fork frequency, and not the cause of MS5B.1 failures. Historical parents are engineering references, not a randomized third arm.

**Fitting:** 12 independent encoder fits, 5,000 updates each, batch 16, same data schedule across seeds. FP32 math attention, deterministic algorithms, field loss, AdamW (0.0006, default weight decay 0.01, fused CUDA), per-fit norm cap 1. Static CUDA graph per fit with dummy warmup then model/optimizer reset. Check finite state and cursors every 250 steps. Terminal weights only, no validation selection. One T4, 60 minutes from allocation including transfers and CPU readout, 45 minutes maximum fit process. No restarts or extension. Stop on integrity, nonfinite, deadline or transfer failure; preserve incomplete receipts and do not qualify partial results. Verify terminal weights on controller and publish before evaluation. Record actual device, cost and release. No credentials or mounted Drive on worker.

## Readout and decisions

[Panel construction](../../scripts/ms5b2_data.py) excludes MS5A/B.1 comparison groups, previous prompts and repeated comparison groups across families. Withhold every new evaluation people group from replacement comparison training. Familiar regression calibration at offsets ≥290031 can overlap original training; individual names, isolated assertions and question frames recur. No ordinary-prose claim. One [CPU evaluation](../../scripts/ms5b2_eval.py), two threads, original parents and each refit's matching original frozen core/decoders; retain all starts and four routes. One call feeds both outputs. Compare whole passages primarily and [sentence splitting](cognition-ms5b1.md) secondarily on identical inputs. Split cannot rescue a failed gate.

- In each start and input language require **≥52/64** pairs for exact unordered facts with multiplicity plus exact query, and separately for the deterministic comparison path diagnostic on predicted fields, in *each* of direct reversal, independent edit, decisive edge, degree-preserving reconnection and mixed dimension. Require **≥63/64** joint on direct reversal. Both pair members must pass. Report generated direct answers too but do not gate the known deficient comparison reader. A separate 64-pair edge panel changes question construction only at the template level; diagnostic, not a paired wording intervention.
- On 128 familiar items per family require ≤6 net losses against original whole-passage on joint extraction, EN output, ES output and both correct separately, each language/start. Invalid output fails its route; overflow rejects the input. Report missing records, duplicates, unsupported records, name/role errors, and wrong counts. Preserve breaks and fixes.
- **Only a full pass** warrants proposing direct-reader work. If both pass prefer C for stronger unseen-structure evidence. If neither passes localize failures without tuning on these panels. No generalization to unseen tools, new cores, natural prose or long chains.
- Primary descriptive B−C contrast: joint paired success on edge, reconnect and mixed (each contains a chain), equally weighted over the 192 world pairs and six language/start cells. Report by start too. Descriptive percentile 95% interval: 10,000 resamples of 64 worlds within each family with replacement (Python Random 19004), preserving all routes and starts together. Conditional on these fits, no formal superiority threshold. Report paired changes regardless of the engineering decision.

## Portable procedure

Use a fresh output path for each stage. The [18B](cognition-18b.md) stream and [MS5A](../../reports/cognition/ms5a.md) original tokenizer, manifest and three parent checkpoints are required. `TRAIN` holds no learned weights; `INPUT` contains the five MS5A files. For a separately authorized replication, after verifying inputs:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
uv run --no-sync python -B -m scripts.ms5b2_prepare "$GROUNDED" "$TRAIN"
cp "$INPUT/manifest.json" "$TRAIN/manifest.json"
uv run --no-sync python -B -m scripts.train_ms5b2 "$TRAIN" "$WEIGHTS" --device cuda --seconds 2700
# Check fit.json terminal hashes; make durable copies before the readout.
uv run --no-sync python -B -m scripts.ms5b2_eval "$INPUT" "$WEIGHTS" "$RESULTS"
```
