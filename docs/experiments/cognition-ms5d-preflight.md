# MS5D · Implementation and structural preflight

[Reviewed protocol](cognition-ms5d.md) · [Practice inventory](../../reports/cognition/ms5d-inventory.json) · [Preflight receipt](../../reports/cognition/ms5d-preflight.json)

**22 December 2026 · COG-RQ-019.** No reasoning model has been fitted or evaluated. This is a pre-fit data, interface and custody check, not a swap result. The two reserved splits have been rendered, checked symbolically and sealed locally. Neither has been scored. No allocation is authorized by this document.

## What was checked

The historical exclusion digest reproduced across 7,318 groups. The original reservation reproduced exactly: two disjoint sets of 320 groups, each with 640 paired-member prompts per language. The direct and path oracles disagree on exactly the 192 positive chains per split. Both labels use the same 8 × 8 field grid. No learned model is called to establish these counts. Across each family the winner on the first member is the first option in 32/64 cases. The render checks exclude duplicate bilingual prompts and over-capacity inputs.

The 5,000 batches contain 24 rows each. The table counts one pass before the fixed 40 repetitions. Distinct rows count ordered fact and query records, not different supervision. Groups can recur between practice families, so do not sum the group column.

| Family | Groups sampled | Distinct rows | Named | Missing |
|---|---:|---:|---:|---:|
| Direct | 6,288 | 19,836 | 20,000 | 0 |
| Independent | 3,895 | 9,954 | 10,000 | 0 |
| Edge | 140 | 18,187 | 15,000 | 15,000 |
| Mixed | 140 | 18,144 | 15,000 | 15,000 |
| Reconnect | 3,768 | 29,758 | 15,000 | 15,000 |

An independent preparation with `PYTHONHASHSEED=19` reproduced the entire training and sealed directories byte for byte. The receipt also checks the people sets reconstructed directly from the practice tensor against the frequency ledger. All 34 identities occur as query options. The union of queried pairs and the union of asserted pairs each equal the 161 permitted pairs. No complete practice group is reserved. In particular the safe-versus-actually-asserted bridge strata coincide here; the two tables are not independent evidence. Edge and mixed repeat a small triangle population. The held-out unit is the full set of people, not an individual name or edge.

The three C.4 readers (steps 125k, 175k and 115k) and their partners were loaded and fingerprinted without inference. The equality core has 266,326 parameters. One encoder, one core and both output decoders use 954,668 parameters per bilingual-output call. The second input encoder brings the installed total to 1,323,138, excluding the spare core.

## Reproducing the preflight

Use the MS5A input directory, selected B.2B encoder directory and C.3 study root described in [C.4](cognition-ms5c4.md). Historical reports supply the pins and exclusion history. Run from repository root in the environment recorded in the receipt. Use a fresh data directory. These commands do not train or score.

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -B -m pytest -q tests/test_ms5d*.py tests/test_train_ms5d.py
python -B -m scripts.ms5d_prepare "$MS5A" "$DATA"
python -B -m scripts.ms5d_preflight "$MS5A" "$B2B" "$C3" "$DATA" reports/cognition/ms5d-preflight.json
```

`ms5d_prepare` defaults to reconstructing the full ledger. An optional `--cache` accepts the JSON list of historical exclusions only after verification against the same inventory digest and population counts. It cannot override the reservation. Practice samples sorted whole groups, then sorted admissible role tuples, uniformly with replacement. Random streams use the protocol seed and explicit block, slot and step tags in [the generator](../../scripts/ms5d_data.py). The stream digest covers little-endian int64 fields then codes for each shuffled batch. The archive digest separately covers serialized tensors. `ms5d_preflight` compares an existing receipt, including source hashes and software versions; a new path creates a receipt instead. A mismatch requires investigation before any run.

Only `train/` is eligible for trainer transfer. It contains a checked manifest, three pins and clean practice/validation tensors. No surfaces, confirmation examples, exposures, family tags on practice rows or fitted weights enter the training archive. `sealed/` stays with the controller, including exact frequency ledgers and the per-assignment exposure table. Reproducing data is not permission to score another copy.

## Execution boundary

A separate decision is required before one T4 fit and the subsequent CPU confirmation. The run controller must pin the source and payload, check noninteractive storage and read-back, enforce the single allocation and absolute deadlines, and retain failed attempts. No personal controller is needed to build or verify these inputs.

- [Training](../../scripts/train_ms5d.py): `run(train, study)` accepts the training directory. `lock(study)` validates all 120 snapshots and independently selects one per start from validation. Save that mapping, compare fit pins to the receipt and require identical locks after publication and restoration. Release compute before confirmation.
- [Swap runner](../../scripts/ms5d_eval.py): `preflight` validates inputs and locked snapshots without inference. `score` is the only real readout, under the original 600-second deadline and an exclusive controller lock. It writes a non-reusable start marker in the sealed directory before the first forward and uses a new output directory. Never delete or reset the marker to retry. Keep all returned masks and observations, including failures.
- [Offline reduction](../../scripts/ms5d_report.py): `build OUT SEALED STUDY REPORT.json` and `verify REPORT.json OUT SEALED STUDY` reconstruct decisions from retained observations. No second scoring pass for a new report. Report stability and fixed endpoints separately from qualification.

The synthetic tests exercise target disagreement, shuffled deletion indices, validation selection, corruption checks, one-core calls, exact replay and gate logic. They do not validate CUDA execution speed, convergence, or measured bilingual interchange.
