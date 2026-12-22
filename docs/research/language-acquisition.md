# How should an independent reader learn a language?

**COG-RQ-018 · Eligible for MS5 design review · 21 December 2026**

[MS4 has since been accepted within a restricted domain](record/COG-J-040.md). The original rationale below explains the deferral. [MS5](ms5.md) reopens the design question without selecting a training programme.

[Decision 039](record/COG-J-039.md) · [Original question](record/COG-J-038.md) · [Complete Antigravity reviews](language-reviews.md) · [18Z counts](evidence/18z.md)

## Why wait?

[MS4](../roadmap/modular-cognition.md#ms4-first-useful-model--bilingual-reading-comprehension) asks whether someone can give a short passage and ask a question in ordinary English or Spanish, then get a supported answer or an honest indication of missing evidence in either language from one reasoning pass. A bounded useful domain may suffice. Requiring a general language faculty first would replace that test with a different research problem. Conversely, narrowing the domain cannot justify teaching writers a grammar, hiding rejected inputs or declaring a synthetic score to be human validation.

Acquiring a corpus introduces rights, contamination and training-budget questions. Building a simulated world introduces choices about what meanings exist. Expanding both while changing the interface would obscure what helped. The next core-interchange work may also reveal what a reusable representation must preserve. Keep these options open without turning any of them into a prerequisite for MS4. A failure on independent writing is useful evidence, not automatic authorization to launch a pretraining programme.

## Future dataset sources

- [CODATA Variable Index](https://ai.codata.org/variableindex) — candidate for future exploration only. Not downloaded or evaluated. Check provenance, licensing, versions and evaluation overlap before use.

## Three approaches to compare later

| Education | What the learner receives before common interface alignment | What could go wrong |
| --- | --- | --- |
| Natural corpus | Self-supervised learning on rights-cleared, versioned English or Spanish text. Frequency lists guide sampling and coverage; a word list alone supplies no usage. | Antonyms can occur in similar contexts. Text alone does not specify our concept codes. Prior exposure to evaluation material could masquerade as transfer. |
| Synthetic grounding | Vary descriptions independently of simulated objects, properties, relations and events. Reuse a property across entities and vary its value for the same entity. | The generator may teach a closed set of patterns or silently solve the reasoning task for the encoder. |
| Combined | Give the same reader both kinds of experience, then the same alignment task. Fix the mixture and order in advance. | A longer training schedule, more target supervision or extra compute can look like a benefit of combining sources. |

Keep a fourth, **alignment-only** reference. With identical reader architecture, initialization policy and frozen partners, compare all four at matched total work and separately at matched exposure. If a full dose of each source doubles the combined budget, include budget-matched single-source controls before claiming synergy. Compare the combined advantage over each source, not just over the reference. Hold the final alignment data fixed and report the cost of acquiring language separately from alignment and inference.

**Example.** A nearly closed door can be *ajar*. A wide-open door is also *not completely closed*, but it is not ajar. Train on contrasts across unrelated objects rather than equating the phrases. A reader could communicate a negated endpoint assertion; the core would combine constraints. This is an illustration, not a claim that the current 118-ID contract already supports degrees. Distinguish learning a meaning from being able to transmit it.

## What evidence would discriminate?

- Cross familiar/new constructions with familiar/new words on fresh, independently authored material. Label exposure separately for pretraining and alignment. Distinguish names, inflections, content and function words, and cases where context cannot determine a novel meaning. Do not mine spent panels for training strings.
- Start with a fixed tokenizer. Measure fragmentation, distinct forms, repeat counts, and per-language results. If changing vocabulary size changes embedding capacity, count it. Retain matched seeds, exposure curves and a separate equal-compute comparison.
- Report exact paired fact recovery, interventions with correct facts or queries, and both answer languages correct. Keep fact recovery as a mechanism diagnostic; an incomplete graph can still yield the right answer. Agreement can also mean two identical mistakes. Test transfer to new predicates before claiming general grounding.
- Revisit a possible lower capacity bound **and** a possible upper range where extra parameters learn task reasoning. Neither is established. A flat curve can mean insufficient data, optimization failure or a restrictive interface. A steep one need not be a phase transition. Better answers without better graphs do not identify reasoning inside the reader. Vary linguistic experience and capacity separately and test what changes when the receiver changes.

## Where we disagree with Antigravity

The [three reviews](language-reviews.md) deliberately preserve a change of advice: diagnose the gap, expand synthetic language at Small, then consider natural text sooner at Wide. Our combined arm and alignment-only control are additions, not Antigravity's original two-arm recommendation.

1. **Cause and capacity.** Wording mattered, but 18Z did not independently manipulate vocabulary, construction novelty and size. Small was useful on some tasks. Neither a 479K ceiling nor a 2M minimum for corpus learning follows. The equal-work reversal does not identify optimization instability. Performance at stopping versus selection does not diagnose memorization by itself.
2. **Decision thresholds.** The reviews' 5, 10 and 15 percentage-point suggestions and 60% error-share trigger are hypotheses, not rules. A small improvement could reflect exposure dilution, corpus mismatch, tokenization, supervision or alignment loss. Define denominators and uncertainty before acting on a comparison. A fresh diagnostic used to choose an intervention cannot also confirm it.
3. **Metrics.** One review calls roughly 38% end-to-end. That is **paired passage extraction** (32.34–38.07%); paired bilingual answers were **51.35–59.95%**. Correct facts improved core accuracy substantially but did not prove a sole bottleneck or a universal ceiling. The proposed 85% meaning target is neither a graph threshold nor the same test population. For a useful reader, judge answer meaning and responsiveness to evidence directly.
4. **What can be learned.** Context or morphology can sometimes identify a previously unseen form. Neither broad text nor simulation guarantees lexical grounding, and success in one simulator does not establish natural comprehension. Spanish morphology and tokenizer fragmentation are plausible explanations to measure, not explanations established by the English/Spanish gap.

## Reopen after MS4

Review independent reader failures and the requirements of the next frozen partner. Decide which distinctions the wire must express, whether an existing model can be evaluated without new training, and which comparison could change a design choice. Then seek separate approval for inputs, writers, selection rules and compute. No corpus, training run or interface change is selected here.
