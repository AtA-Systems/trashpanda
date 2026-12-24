# MS6 · Can a separately trained verifier reject the wrong person’s value?

Owner: [COG-EXP-020S2J](../research/record/COG-EXP-020S2J.md)

**Exploratory, 24 December 2026.** [Design and prior work](../research/record/COG-J-098.md). Local CPU, two threads, one 30-minute budget including any interruptions. No reader updates, GPU, external text, search, hand-marked spans or thresholds selected on test results. Stop on invalid inputs, nonfinite output or resource limit. Preserve the frozen inputs and previous evidence.

## Decision unit

Reuse the [S2I release and scoring](COG-EXP-020S2I-protocol.md) and [file pins](../../reports/cognition/COG-EXP-020S2I-inputs.json). Form English passage states without questions, then encode questions separately; cache final states and top ten-token-limited span indices. No access to alternatives at decision time. One binary logit per question and passage: **accept only if this passage supports the proposed exact answer for this person**. A plausible value for somebody else is insufficient evidence, not necessarily a contradiction. A wrong span on a supported question is a negative training example, but rejection still fails to deliver the supported answer at evaluation. No credit merely for predicting the right answer type.

## Material

The generator in `scripts/ms6_s2j.py` fixes all templates and splits. In 96 fit families use two synthetic names sharing a prefix, one quantity and one ISO date, three wording/object combinations. Each name is queried for each property, both names exchange assignments, both sentence orders occur. Each document and each question occurs with two supported and two unsupported counterparts. All 16 decisions must be right for a complete family. Query-only or passage-only rules cannot solve a family. Hold out 24 name pairs and all associated values from fit. Evaluate the same 24 pairs under three conditions; these are not independent samples.

- **Names:** training sentence and question forms, unseen entities and values.
- **Wording:** same passages, changed questions.
- **Roles (primary):** changed questions, fronted date, both names in each sentence, giver closer to the quantity than recipient. A second clause distinguishes registering from waiting. This is a combined shift, not an isolated causal test of syntax.
- **Prior:** S2I’s 16 changed-wording two-passage families as independent accept/reject decisions (256). Different names and predicates. Post-selection diagnostic, not independent replication.
- **Values:** S2I’s 192 changed-wording supported cases with two competing quantities or dates. Check for loss of usefulness from excessive rejection. Require exact reproduction of prior extracted strings; re-encoding is necessary for hidden states not present in the old receipt.

## Comparisons

1. Raw top span score: optimize strict acceptance threshold on fit only, maximizing correct binary labels; choose largest tied threshold.
2. Span: frozen start/end query CLS vectors and contextual states at the model-selected span boundaries. Project each pair to 48 dimensions; compare vectors and elementwise product with a small binary head.
3. Context (primary): same plus four heads of attention over all frozen passage states, using query plus span projections, with no explicit positions or token IDs. Feed context and its interactions with both projections to the head.
4. Masked control: retrain context with the span projection zeroed and all selected span positions excluded from attention. This still indirectly exposes selection and contextual information, not a pure question-only control.

Fit-only mean centering for tokens and questions, unit normalization rescaled to square root of width. Frozen feature cache; no gold locations, source text, candidate names, family indices, relation fields or peer scores enter a verifier. Matched example order by seed 11, 23, 47. Twenty epochs, 64 decisions per batch, 480 updates per fit. AdamW 0.001, decay 0.01, clip 1, binary cross entropy. Terminal weights only; accept above zero. No validation tuning. Report all arms including failures; controls differ in capacity.

## Decision

Use the mean over the three context fits, not a selected seed. On **roles**, require ≥75% supported exact delivery and ≥75% unsupported rejection, ≥50% all-16 family success, and ≥10 percentage points more balanced accuracy than the fit-calibrated score. Balanced accuracy averages delivery and rejection because both classes have equal counts. Also retain ≥90% exact delivery on **values**. Compare span and masked results before attributing any gain to context. Otherwise do not advance this verifier. No isolated diagnostic qualifies grounded QA, general NLI, Spanish transfer, interchangeable encoders or a general cognitive core.
