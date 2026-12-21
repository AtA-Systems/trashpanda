# MS5B.2A · Does reversing equivalent comparisons trigger extra records?

**21 December 2026 · COG-RQ-019 · Diagnostic only.** [Prior result](../../reports/cognition/ms5b2.md) · [Decision 044](../research/record/COG-J-044.md). Both English 18002 fits produced four records on every three-fact *younger* reconnection passage in a post hoc slice. This study tests the prediction on fresh material. It cannot qualify a failed fit or assess a learned core.

## Inputs and intervention

[Generate](../../scripts/ms5b2a_worlds.py) 64 ordered assignments of five distinct familiar names, seed 19005. Exclude unordered ABC triples and ABCDE sets used as full comparison groups in the earlier MS5 panels or B/C training. Do not exclude individual assertions or every subgraph. Use repository templates only. No prior panel scored. No training or data acquisition.

1. Two facts: A > B, B > C. Add an independent D > E for the three-fact control. For the reconnected three-fact target use A > B, B > E, D > C. These are role assignments, not question-answer tasks. Both three-fact graphs contain a chain. Adding a fact also changes participant count and length.
2. Repeat in age and weight dimensions. For each edge either state its forward predicate or reverse its arguments and use the inverse predicate. Enumerate all masks and all sentence permutations. This preserves meaning *within* a graph and dimension. Inverting changes word choice and role positions together. The two languages express the same specifications.
3. Use [MS5B.2 terminal hashes](../../reports/cognition/ms5b2.json), all B/C × 18001–18003 × EN/ES fits. One [whole-passage read](../../scripts/run_ms5b2a.py) of 13,312 passages per encoder, no question, core or decoder. Preserve original tokenization, one fixed padding width per language, batch 128, canonical hard field IDs. No filtering or correction. Save every seven-slot grid and verify hashes before reduction.

## Outcomes fixed before inference

**Target contrast:** English 18002 reconnected three-fact graphs. For each assignment subtract the fraction with too many records across all 36 mixed older/younger renderings from that across six all-younger renderings. Average equally across B and C and across assignments. Report both arms and the descriptive 95% percentile interval (10,000 resamples of 64 assignments with replacement, Python Random 19006, keeping arms, masks and orders paired). A positive interval with both arm estimates positive supports a repeatable difference in this targeted slice, not a population claim. Compare all-older and heavier/lighter controls before interpreting.

Report all other starts and Spanish descriptively. Inspect two versus three facts, the two three-fact graphs, sentence-order sensitivity and both uniform directions versus mixed. Exact means unordered complete **surface** facts including multiplicity and original roles. Also count too many/few records, missing premises, surplus with all gold retained, and nonempty self-links. A count error is not evidence of a particular learned mechanism. No effect changes the earlier gates. No follow-up training authorized.

**Cap and handling:** one CPU-only Colab runtime, two Torch threads, 30 minutes from allocation, no accelerator or network during scoring. Stop on hash, shape, transfer or runtime failure. No adaptive retries or checkpoint selection. Verify the download before release. Aggregate from retained grids offline. Record host, versions, times, pins and deviations.
