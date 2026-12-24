# MS6 · Pretrained reader screen

Owner: [COG-EXP-020S2D](../research/record/COG-EXP-020S2D.md)

[Pre-score decision](../research/record/COG-J-086.md). One exploratory CPU comparison, not a test of MS6 qualification. Use only constructed prompts and the pinned public SafeTensors and tokenizer files in `reports/cognition/COG-EXP-020S2D-inputs.json`. MiniLM English, BNE Spanish, mDeBERTa both. No other model selection or tuning. Run once per model with two threads, at most one CPU wall hour overall; one model in memory at a time. Stop on digest mismatch, incomplete weights, invalid outputs or unavailable resources. Preserve finished scores. No external inference.

## Native head

Use `scripts/probe_ms6_pretrained.py` as the fixed prompt and scoring specification. Supply question and passage jointly. Maximize start plus end logits on nonempty context tokens only, up to 30 tokens, earliest ties. Return no answer if the first-token null score equals or exceeds that maximum. No language-specific threshold fitting. Exact surface match after trimming only; record the best non-null span separately to distinguish boundary errors from rejection.

- Reuse the eight [writer](../../reports/cognition/COG-EXP-020S2C-report.md#intermediate-writers) fact pairs per language. Query each person in both assignments. Primary: complete four-way families out of eight. This is free extraction, not the writers' forced choice. A fixed word choice cannot solve a family.
- For invented names, quantities and ISO dates, eight pairs each, query both people in both assignments. Replace only the queried person in the supporting statement with Rosa for the paired unsupported version. Keep the queried person in the introduction and both values in the passage. Score exact answers, abstentions and all eight decisions correct per pair. These are constructed strings, not certified absent from pretraining.
- Ask who acted or who performed the pronoun-linked action on each of the original 36 assessment triples per task. Include reversals and rewordings. Use the same assumed name genders as the original. No native yes/no negation test: an extractive head cannot return arbitrary labels.

## Passage-only comparison

Reuse the [locked diagnostic](../research/record/COG-J-077.md), including 64 fit and 36 test families per task, three variants, fixed linear readout, seed-47 shuffled control and existing spelling/position controls. Feed the passage alone. Mean pool final-layer tokens overlapping the marked UTF-8 spans, converting tokenizer character offsets to bytes. No new layers, tuning or encoder updates. Report all-three-correct families first, then item counts. Compare with the S2 untrained and trained baselines; high negation alone is not evidence. Joint QA versus a linear readout differs in both input and decision rule; it cannot isolate a causal effect of the head.

## Interpretation

Prefer a candidate for further testing only if it solves more than half the four-way swaps and exceeds half separately on supported exact match and unsupported abstention in each value class for its intended language. For a shared candidate require both languages. These are screening thresholds, not statistical claims. Treat passage-only access as a separate question: check agent and reference against controls before proposing an interface. Count failures rather than silently normalizing them. Related templates, public pretraining exposure, familiar QA formats and repeated diagnostic use rule out general comprehension claims. No cross-language route, partner swap or independent core is tested.
