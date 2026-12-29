# Do new issues improve working repairs at a fixed training step?

Owner: [COG-EXP-050](../research/record/COG-EXP-050.md)

## Arms and limits

Run `lora-repeat` then `copied-wide`. These are the two remaining step-256 checkpoints specified before [048](COG-EXP-048-protocol.md), not selected by performance. Reuse the stock [046](COG-EXP-046-protocol.md) and copied-repeat 048 receipts plus the [049 diverse LoRA](COG-EXP-049-protocol.md) receipt without generation. The [runner](../../scripts/ms8_curriculum.py) requires the unique step-256 bundle digest for each method in the [042 repeated](COG-EXP-042-protocol.md) and [047 diverse](COG-EXP-047-protocol.md) receipts. Preserve all four endpoints regardless of diagnostic scores. No additional updates or inference on a completed configuration. The comparison matches updates but changes examples, order and supervised tokens (19,946 diverse vs 18,728 repeated including the common first pass).

New extension allocations only, starting no earlier than 9:17 AM CST on 26 December 2026. Two hours per arm from first launch including release and replay. No launch without full headroom before 9:17 PM CST on 27 December. Up to three retries only on transient pre-inference weight-transfer failures within the same deadline, after separate verified publication and exponential backoff beginning 60 seconds after publication. No recovery for a generated partial panel. Stop on any other failure. One owned T4; verify, publish and release separately before proceeding.

## Procedure

Follow 048 unchanged except for the arm and checkpoint. One NF4 C14 model on T4, final block intervention, seed 42, greedy batches of four, cap 1,024, no revision. All 24 two-module issues, plain then negative, both with public example. Run `python -m scripts.ms8_curriculum ARM --checkpoint train-256.pt > private.jsonl`, release and then `python -m scripts.ms8_curriculum ARM --grade private.jsonl`. Use 030 WASI assets and Wasmtime 51.0.0; no native execution. Require 50 records, exact 046 prompt token hash and order, two matching grades plus independent controller replay. Keep solutions and weights private. No partial scores.

## Decision and reporting

Primary contrasts: wide versus repeat **within each method**, at issue level (both wordings must pass public and hidden checks). Report wins, losses, ties and exact two-sided binomial discordance probabilities using `python -m scripts.ms8_curriculum_compare METHOD` (METHOD is `lora` or `copied`) on published receipts. Treat the two comparisons as a family, requiring positive net wins and p below 0.025 for a method-specific signal. Secondary descriptive comparisons: each trained arm versus stock and copied versus LoRA under each curriculum. Report raw counts and distinguish ties from evidence of equivalence.

Report both-way passes by domain, public and full passes per wording, public-only regressions, caps, syntax and format errors, answer identity counts, tokens, time and peak memory. Inspect the first paired gain and loss in fixture order for each primary contrast where present, otherwise the first wide public-only success. Discuss violated constraints, not just answer overlap. These synthetic fixtures can miss regressions and cannot establish repository or frontier-model parity. The stock baseline and 042 validation diagnostics were already known; the 046 panel was not used for training or checkpoint selection.

The [048](../../reports/cognition/COG-EXP-048-report.md) and [049](../../reports/cognition/COG-EXP-049-report.md) zero paired counts were known at registration. The planned contrasts are descriptive, not blinded confirmations. Diverse LoRA cannot exceed the repeated control on this endpoint; the remaining LoRA measurement distinguishes a tie from a loss.
