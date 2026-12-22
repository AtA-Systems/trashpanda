# MS5C · Establish a direct-evidence reading reference

**COG-RQ-019 · 21 December 2026.** [Prior decision](../research/record/COG-J-046.md) · [Encoder qualification](../../reports/cognition/ms5b2b.md). MS5C tests a reader, not transitive reasoning. No changes to the tokenizer, categorical schema, six selected encoders or original matching decoders. No learned router or rule at inference.

## MS5C.0 · Frozen language boundary check

**Freeze before inference.** Earlier comparison tests did not require decoding a conflict label or preserving two contradictory assertions about the same endpoints. If the fixed language components cannot support these cases, changing the core cannot restore a lost distinction.

- Verify the [MS5B.2B aggregate](../../reports/cognition/ms5b2b.json), pinned tokenizer and parent systems (18001–18003) and independently selected encoders. Use each frozen decoder on all 34 names plus `not specified` and `conflicting information` supplied directly through the answer codec. Require exact text in both languages for every start, no invalid generations.
- Reserve [future validation and confirmation](../../scripts/ms5c_worlds.py) before drawing the separate [diagnostic](../../scripts/ms5c_preflight.py). Seed 19010, 64 fresh four-person assignments. Compare contradictory direct statements against consistent inverse paraphrases, with the same unrelated assertion, query, names and word counts. Example: `A older C; A younger C` versus `A older C; C younger A`. Only the former requires conflict. The unrelated assertion is unchanged. Use synthetic repository templates. Exclude exact MS5 comparison groups, C encoder training groups and new MS5C validation/confirmation groups. Never use probe groups for fitting or selection.
- Encode each passage and question once, whole, through the original event codec. Per input language and start require ≥52/64 pairs on exact unordered facts with multiplicity plus query, and separately ≥52/64 on deterministic direct lookup over predicted fields. Record individual contradiction and consistent counts. Lookup is diagnostic only. No core call, model updates or scored MS5C validation/confirmation. Cap: one local CPU pass, two Torch threads, 120 seconds. Stop on integrity or runtime failure, no retries. Retain all grids and hashes. A failed boundary blocks the proposed full reader fit; do not remove conflict cases or relax the gate.

For separately authorized reproduction with the five MS5A files in `INPUT` and six selected MS5B.2B state dictionaries in `WEIGHTS`, use a new destination:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m pytest -q tests/test_ms5c*.py
timeout 120 uv run --no-sync python -B -m scripts.ms5c_preflight "$INPUT" "$WEIGHTS" "$DEST"
```

**Panel pins.** SHA-256 over default Python JSON with sorted keys. Diagnostic `c34ef6edec1958e89b3829f183f5cb80f802089fc6adee32d7f226cd54ecb8a3`. Reserved validation `7e23e02112bf8d76a41c22c2cf493488db8606a1cb60d088996df008e30eb474`, confirmation `780506d3e98edfa8f683ff20ed1245afd80d7a6b470f19668cfd984b91c54560` (seed 19009). The later splits each contain 64 pairs per comparison family and 128 rows per familiar task. With only 86 fresh two-person groups left, direct reversal uses 32 single-assertion pairs and 32 pairs with a fixed distractor per split. Report both strata, not as an unchanged replication of 64 single-assertion pairs.

## MS5C.1 · Conditional proposal, not frozen or authorized for training

Only after passing both boundaries, propose an independent 18B categorical core from each original initialization. Train on supplied clean records and answer codes only. Use `s18b_data.resolve` as the direct supervision rule; a chain never licenses its unstated conclusion. Include supported answers, irrelevant edits, missing evidence, contradictory statements and consistent paraphrases. Balance answer position, surface orientation and record count within answer classes. Preserve the seven familiar families. Keep the two reserved splits, diagnostic and previous comparison worlds out of training. No encoder/decoder gradients, inferred targets, transitive labels, text or family features. The future reasoning fit must remain independent.

Compare the original core, 5k, terminal and independently validation-selected core on the **same** frozen partners. Require correct answer codes on supplied fields first. Then inspect codes on predicted fields and generated text EN→EN, EN→ES, ES→EN and ES→ES, both outputs from one call. Include predicted-field lookup, blank-core and query-only controls, and decoder checks on supplied meanings. Report false refusals on answerable cases, false assertions on missing cases, conflict versus consistent errors, broken/fixed pairs and rejection rates separately. Correctness on a uniformly missing family alone cannot demonstrate reading. Never allow one start or language to compensate for another.

Candidate budget for discussion: one T4, three starts, at most 50,000 steps each, validate every 1,000; 60-minute allocation cap. Report duration, selection, plateau and stability separately, including late declines. Before any fit, agree and freeze the training mix, validation objective, independent stopping/selection rules, compute and checkpoint handling, family and retention gates, controls, and fresh downstream interchange reservations. Neither this proposal nor a language check authorizes an allocation.
