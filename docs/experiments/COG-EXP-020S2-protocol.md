# MS6 · Corpus learning before interface alignment

Owner: [COG-EXP-020S2](../research/record/COG-EXP-020S2.md)

**Proposed · [sequence](../research/record/COG-EXP-020S2.md#experiment-sequence).** This study owns the common data split and resource rules. The training corpus teaches language; the small assessment panels test what survives. Neither the award vocabulary nor its 30-family pilot defines this population.

## Establish independent partitions first

1. Sample native English and Spanish across news, explanatory prose, public information and long-form narrative. Balance sources within genre; report Spanish regional coverage. Record publisher, version, language evidence, permitted uses, provenance, hashes, preprocessing, exclusions and known prior model exposure before selection. No source is implied by this proposal.
2. Reserve publishers and at least one genre for transfer tests. Group document versions, translations, near duplicates, shared stories and focal entity aliases across languages before splitting. Audit auxiliary corpora, anchors, labels and distractors. Quarantine unresolved overlaps. Hold out focal entities rather than every incidental word. Separate unseen names from unseen constructions and new combinations of familiar words.
3. Allocate distinct groups to acquisition, alignment, core training, each study’s development panel and sealed [confirmation](COG-EXP-020S5-protocol.md). Lock a separate, training-only multilingual anchor inventory before fitting. Never promote a spent diagnostic to confirmation. Stop on unverifiable provenance or inadequate coverage.

## Acquisition curve

Train English and Spanish encoders from scratch on masked-span reconstruction with identical architecture, byte-level tokenizer policy and independent weights. Train separate causal writers on the same permitted monolingual streams; retain their checkpoints for [S3](COG-EXP-020S3-protocol.md). No partner gradients, QA supervision or parallel texts during acquisition. Fix parameter count within each component and log the cost of both. Defer model-size sweeps.

Proposed checkpoints per language and component: **0, 10M, 100M and 1B processed tokens** on nested, genre-stratified streams. Zero means no prior language training; give it the same subsequent supervision. At 100M compare fresh text against cycling the first 10M for equal work. Report unique bytes, total exposures, tokenizer fragmentation, FLOPs, truncation and per-language learning curves. An exposure curve alone does not identify the effect of diversity. Keep [synthetic and mixed education](../research/language-acquisition.md) for a separately budgeted comparison, not extra uncounted training.

At each checkpoint use identical small, frozen-backbone probes trained on the same labels for role binding, negation and cross-sentence reference. Report held-out bits per byte within objective and complete contrast accuracy by phenomenon. Include a shuffled-label control. Require improvement over zero on the worst-language mean contrast score and above-control performance in both languages. If no learned checkpoint qualifies, diagnose acquisition before interface fitting. Advance the cheapest qualifying checkpoint and the largest eligible one, plus zero as a control; do not cross every training dose with every later arm. The 1B tier requires separate review after 100M, not automatic escalation.

## Shared execution and scoring rules

All numbers in this series are design proposals. Before each study freeze the runnable specification, datasets, primary outcomes, decision margins, starts (11, 23, 47), hardware, total FLOP/time and memory caps, stopping conditions and recovery policy. Obtain separate execution approval. Charge pilot fits, failed starts, alignment, codebooks and selection. Stop on cap exhaustion; preserve the last valid checkpoint and remaining budget. Verify and record each outcome separately before the next study.

EN→ES means English question and supplied English passages, Spanish answer; score EN→EN, EN→ES, ES→EN and ES→ES separately. Count missing or malformed outputs as errors. Report counts per start, paired group intervals and worst-route results, never treating seeds, edits or output languages as independent documents. Development selects candidates only. No sealed scores before S5, no search, no MS5 checkpoint requalification.
