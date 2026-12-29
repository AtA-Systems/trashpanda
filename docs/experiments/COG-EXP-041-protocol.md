# First-answer 30B maintenance on the second panel

Owner: [COG-EXP-041](../research/record/COG-EXP-041.md)

## Question

Can the 30B deployment pass either wording, and especially both, on issues where the stock 14B coder previously passed neither? This is exploratory: the [second maintenance panel](COG-EXP-033-protocol.md) and its 14B results are already known. Use only the stock 14B first answers in [the existing receipt](../../reports/cognition/COG-EXP-033-stock.jsonl), not repairs or trained arms. The earlier study remains deferred. Do not pool the two panels.

## Inputs and comparison

Follow the [first-answer protocol](COG-EXP-040-protocol.md) including the same stock IQ3_XXS deployment, hardware, direct input, validation, diagnostics, hidden tests for the selected cases, and paired issue analysis. Change only the panel to all twelve 033 issues in both wordings. The primary outcome is the number passing the full suite under both wordings. Also report plain and negative public and full counts, hidden failures, format failures, caps and paired wins/losses/ties. Describe the first discordant issue each way and first public pass failing hidden tests if present, in source order, plain first. Zero counts cannot establish equivalence. Report timing and sampled memory. No feedback, repeat, partial score or attribution to size alone.

## Replay

Use `fresh=True` in both `prepare` and `score` in `scripts.ms8_gguf_maintenance`. Reference token lengths 257–352, total 7,268. On the single unprivileged T4 worker run:

```sh
python3 -I scripts/ms8_gguf_maintenance.py --panel panel.json --sha256 66e4b508bbdc910c2756dc502d099fca9ebeda5892dc6431cdf424d98ffd8f33 --run runs/private-second
```

Seed 42, 2,048-token context, 1,024 new tokens per request, sequential and uncached. Two hours total including release and controller grading, never past 26 December 2026 15:17 UTC. Keep logs and answers private. Verify all 24 records and regrade twice in isolated WASI after release. No native candidate execution.
