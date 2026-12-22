# MS5C.4 · Option A bilingual reader qualification

**One CPU confirmation, 22 December 2026.** This tests the previously chosen [C.3 equality design](../research/record/COG-J-051.md), not a blind refit or a swap with learned reasoning. Lock C.3 validation-selected steps 125k/175k/115k for 18001/18002/18003 before scoring. Use the same selected MS5B.2B English and Spanish encoders and generation-22 categorical decoders for each seed. No training, further selection, replacement starts, alternate checkpoints or GPU.

## Amendment and limits

The [inventory](../../reports/cognition/ms5c4-inventory.md) found only 22 fresh standalone groups. Replace the old combined 32 single + 32 distractor direct score with **two mandatory gates**. Require 22/22 single-assertion reversals and at least 63/64 direct reversals with a fixed unrelated distractor. Do not pool. Even 22/22 has less precision than 32/32. These groups appeared in 18A and as subqueries in larger C panels. The inputs are fresh under the complete comparison-group rule, not new identities or wholly unfamiliar combinations. The decision to use equality followed C.3 results. This study is specific to 34 identities and the tested controlled grammar.

[Generator](../../scripts/ms5c4_data.py), seed 19020. Fully exclude prior comparison panels, practice groups, probes and 640 reserved downstream groups. Use all 22 remaining two-person groups once. The single-assertion reversal design balances dimension, inverse wording, direction and first-member winning side 11/11 each. Query order differs 10/12 by parity. Other comparison families follow C.3. Retention uses the first 128 fresh prompts per familiar family, not a claim of novel training structures. Total: 598 comparison pairs and 896 familiar items per start. No reseeding. No validation split. Freeze the panel identity, protocol, weights and source hashes before the first model call on this panel. No retries.

## Decision rule

Carry forward the [C.1 gates](cognition-ms5c1.md#shortcut-controls-and-gates) except the direct split above. At each start, require both direct gates plus ≥52/64 separately for independent, edge, reconnect, mixed, conflict, repeat, scope and dimension, and ≥26/32 within each equal/unequal frequency scope stratum. Both members must succeed together. Apply every floor to supplied-field exact codes, predicted-field codes for each input language, and both generated answers together for each input language. Report all four input/output routes. Retention: ≤6 net losses per 128 relative to the original core for each familiar family, separately on supplied and predicted codes, individual outputs and joint outputs per input. All starts must pass. No pooling to qualify.

Run original, selected, query-only and blank routes. Erase facts before packing for query-only; require zero supplied-field direct reversal pairs on both sets. Neither ablation may satisfy the standard comparison gates. All blank codes and outputs must be rejected. Use the unchanged one-core-call system for each text input. Record deterministic lookup and supplied-meaning decoding as diagnostics only. Require unchanged weight fingerprints and exact original token, grid, answer code and text replay after reinstallation. Any integrity error invalidates the run. Retain per-item masks, breaks/fixes, error counts and descriptive Wilson 95% intervals per metric; seeds and languages do not multiply the independent assignments.

## Reproduction and custody

Two local Torch threads, 600 s cap on readout. Before scoring: synthetic dry run with dummy weights, negative controls, hash validation and restoration checks. Input is the MS5A directory, encoders the B.2B selected weights, study the C.3 artifact directory. Use new destinations only for an explicitly authorized replication. No repeat scoring to regenerate a report.

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m pytest -q tests/test_ms5c4.py tests/test_ms5c4_data.py
uv run --no-sync python -B -c "from scripts.ms5c4_data import panel; from scripts.ms5c2_report import write,Path; write(Path('panel.json'),panel())"
uv run --no-sync python -B -m scripts.ms5c4_eval preflight INPUT ENCODERS STUDY panel.json OUT
timeout 600 uv run --no-sync python -B -m scripts.ms5c4_eval score INPUT ENCODERS STUDY panel.json OUT
uv run --no-sync python -B -m scripts.ms5c4_report build INPUT panel.json OUT RESULT.json
uv run --no-sync python -B -m scripts.ms5c4_report verify RESULT.json
```

The evaluator checks the canonical SHA-256 against its frozen `PANEL` constant. Building uses retained observations only; verification rederives decisions without private checkpoints or inference.
