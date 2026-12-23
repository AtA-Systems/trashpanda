# MS6 · Writer isolation

Owner: [COG-EXP-020S3](../research/record/COG-EXP-020S3.md)

**Proposed. No execution authorized.** Use [S2 writer checkpoints and shared splits](COG-EXP-020S2-protocol.md) and the [S2B transport policy](COG-EXP-020S2B-protocol.md). The input message comparison does not also change the answer contract.

## Training

Compare independently pretrained writers against random initialization at identical answer-alignment exposure. Train each on monolingual short answers from gold answer records only. Share no weights. Count pretraining separately. A record contains either `abstain` or one typed value: a name (only the selected span’s UTF-8 bytes), a date (normalized year, month and day) or a quantity (normalized number and unit). Supply no question, evidence, surrounding context, source language or other model states.

## Tests and controls

Test unseen names, dates, units and compositions withheld from writer alignment. Contrast a literal renderer and a deterministic locale-aware formatter with learned writers; do not credit the writer with normalization done upstream. Test exact copying of unseen names separately from obligatory reexpression of unseen dates and quantities. Require target-language month names and spelled-out units absent from the input. Freeze acceptable renderings and abstention phrases before confirmation. Count a rendering as correct only if it preserves the full value and matches an accepted form.

At evaluation, mask the name payload or numeric fields while retaining type. Compare intact and masked accuracy on the same items. Include a literal-copy baseline to check that reexpression cannot pass by copying.

## Exploratory sentence generation

After locking the short-answer writers, test a separate copy on a disjoint development panel. Supply a correct proposition for a one-sentence paraphrase or two linked propositions for a multi-sentence answer. Include unfamiliar names, negation and references across sentences. Record any extra training, input fields and cost separately: a single typed value cannot specify these relationships.

Have independent speakers score preservation of each fact, unsupported additions, reference consistency and fluency by language and response length. Compare literal rendering with required paraphrase. Report omissions and contradictions even when the short answer is right. These scores cannot select or disqualify the short-answer writer, change S5 thresholds or block consideration of MS7.

## Proposed short-answer gate and cap

For every route and start, require ≥95% accuracy separately on names, dates, quantities and abstentions, and a ≥50 percentage-point drop under masking for each value type. Cap answer alignment at 10,000 updates per writer per start, including development. Prefer the cheapest qualifying learned writer per language, reporting formatter performance separately. Stop if either language lacks one. Freeze writers, output contract and admissible forms before [S4](COG-EXP-020S4-protocol.md). Success covers short answers, not unrestricted generation.
