# Held-out modular arithmetic generation

Owner: [COG-EXP-026](../research/record/COG-EXP-026.md)

## Question

Does the [final 64-update adapter](../../reports/cognition/COG-EXP-025-report.md) improve arithmetic generation inside its training model and after transplant into the selected hybrid? This is a same-generator test of a learned update, not evidence of general reasoning, native Thinking performance or superiority to full fine-tuning.

## Design

One Tesla T4 per arm, sequentially: III, IIIA, TIT, TITA. The first three letters follow [the frozen partition](COG-EXP-022-protocol.md); suffix A means the same Instruct adapter on blocks 9–26, never retrained for the Thinking shell. Both adapted arms use identical additional parameter count and training compute. The primary contrasts are IIIA minus III and TITA minus TIT. No new tuning or checkpoint selection. A gain in both shells requires both two-sided paired 95% lower bounds above zero. A gain in only one is shell-specific evidence, not proof that the effects differ. Use the [paired bootstrap](../../scripts/ms8_choice.py) with 10,000 question draws, seed 42. No published model panel exists for this custom generator.

Use all 256 examples from `example(43, i)` for indices 0–255. Verify no exact prompt overlap with seed 42 training and no duplicates. JSON panel SHA-256 `1abbfc12f0a11689d479858418dba2890919708f3549d6dc4bcbbbd279dd4936`. Never condition on correct intermediate residues. Use the same pinned Instruct chat template and tokenization for every model, without demonstrations, matching the training interface rather than native Thinking. Require matching input fingerprints. FP16 base, FP32 adapter projections where present, seed 42, greedy generation, batch eight, stop at Instruct EOS or 160 new tokens. Allow 30 minutes per arm including setup; stop before 26 December 2026 15:17 UTC. Preserve failures, no partial scores.

## Scoring and replay

Primary: correct final residue over all questions. Extract exactly one standalone case-insensitive `Final:` line followed by one to three ASCII digits and optional horizontal whitespace. Missing or ambiguous answers count as incorrect. Score a parseable answer even if capped. Report invalids, cap hits, and exact worked-answer matches after trimming outer whitespace. Exact matches reward formatting and are secondary. Keep only predictions and diagnostics, not generated text.

Use the [fit environment](COG-EXP-025-protocol.md), with NumPy for paired analysis. Run `python -m scripts.ms8_residue --arm III > III.jsonl` and substitute each arm. For adapted models add `--checkpoint FILE` with the [recorded update-64 digest](../../docs/research/evidence/COG-EXP-025-evidence.md#fresh-fit). For an independent fit, verify the plan and state and substitute its local digest in `ADAPTER` before evaluation, recording the change: serialized archive hashes need not reproduce. Score with `python -m scripts.ms8_residue --score IIIA.jsonl --against III.jsonl` and likewise for TITA versus TIT. Checkpoint files are not distributed.
