# MS6 · Does grounded answering survive a fresh panel?

Owner: [COG-EXP-020S5](../research/record/COG-EXP-020S5.md)

**Proposed only.** Follow [S2 sampling and scoring](COG-EXP-020S2-protocol.md) and [S4 family construction](COG-EXP-020S4-protocol.md). Evaluate eligible systems once on fresh native prose including reserved publishers and the held-out genre. Propose 1,200 families per input language, 400 per answer type, subject to precision and resource review before freeze. Sample one family per independent document/entity group, including its natural negative. Report per-genre and length breakdowns; a pooled pass is not a pass in every genre. Lock manifests, acceptable renderings, scoring code, model hashes, starts, comparator budgets and analysis before unsealing. No checkpoint selection, retries for low scores or panel reuse.

## Proposed decision rule

| Measure | Denominator | Minimum |
| --- | --- | --- |
| Exact supporting sentence set | All supported cases | 85% |
| Correct value in accepted target form | All supported cases, separately for names, dates and quantities | 85% |
| Joint correct evidence and answer | Unedited supported originals | 80% |
| Explicit abstention with no citation | Removed support and natural negatives separately | 90% |
| Entire contrast correct | All families; require joint success on all four cases | 70% |

Use the original, changed and paraphrased cases as the supported denominator. Report changed-request probes separately. Allow any adjudicated minimal support set. A supported case needs both evidence and answer for joint credit. Report false refusals and unsupported assertions separately. The family target requires consistency, not just frequent correct answers. These proposed floors prioritize avoiding unsupported claims; they are not production safety guarantees.

For each arm, route and start report counts and one-sided 95% lower bounds from 10,000 bootstrap resamples of independent document/entity groups, carrying all variants together. Use paired resamples for system differences and report two-sided 95% intervals. Before freeze, simulate precision under the planned group sizes and set simultaneous lower bounds across gates and arms using a Bonferroni-adjusted tail (increase resamples for tail resolution). If all families succeed, use an exact binomial lower bound on complete-family success instead of a degenerate bootstrap interval. Do not pool starts. Require every adjusted lower bound to meet its floor. A point miss fails the proposed gate; passing points with insufficient precision is inconclusive.

## Which claims survive?

- **Grounding:** at least one intact frozen-partner system meets all adjusted floors for evidence, short answers and abstention across all four routes. This is the base milestone test. Exclude [exploratory generation](COG-EXP-020S3-protocol.md#exploratory-sentence-generation) from every qualification denominator.
- **Transfer:** the English-only core must independently meet the same floors. No Spanish core tuning.
- **Replacement:** repeat the [S4A swaps and restoration](COG-EXP-020S4A-protocol.md) on the sealed panel with simultaneous paired bounds. Without this, claim only compatibility of the tested partners.
- **Hybrid advantage:** require a locked simpler comparator on the same cases and the [S2B cost or quality margin](COG-EXP-020S2B-protocol.md), now on complete grounded families, not probe scores. Without that comparator or adequate precision, make no superiority claim. Preallocate error rates across confirmatory claims before opening data.

## Is reuse worthwhile?

Compare on identical supplied passages against direct end-to-end QA, a text handoff translating to English for QA and back for output, and a fresh same-size modular refit. Require evidence IDs and abstention from every system. Match installed parameters and total training work to the modular candidate within 5%, including translation and partner training; disclose supervision differences and label unmatched runs descriptive only. No undeclared pretrained services. Cap each comparator at one fit per start. Report paired repairs and regressions, serialized bytes and [full resource accounting](../research/architecture.md#what-performance-means-here) on the same hardware, including cumulative development cost.

A qualifying arm supports a bounded MS6 demonstration, not general comprehension. Only an English-only pass supports transfer. Report cost and quality trade-offs separately; no superiority claim from passing alone. Preserve failures and replay receipts for independent verification and a journal decision before considering MS7. No search or automatic progression.
