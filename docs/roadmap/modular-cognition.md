# Modular cognition: five research milestones

> **Archived.** For current work, see the [research roadmap](../research/roadmap.md).

[Historical experiment sequence](../research/record/Cognition-Roadmap.md)

These design notes preserve the proposed sequence. See the [study catalogue](../research/experiments.md) for execution status and [findings](../research/findings.md) for outcomes.

The historical notes label MS1–MS3 complete within their tested scope, describe
[MS4 as accepted within a narrower scope](../research/record/COG-MS-004-Results.md),
and point to [MS5 as in design](../research/ms5.md). These labels are not
reviewed or published findings. See the [current roadmap](../research/roadmap.md).
This roadmap does not change earlier results, freeze an experiment protocol or
authorize a run.

## MS1 and MS2: working prototype and bilingual integration

[MS1](../research/record/COG-MS-001-Results.md) delivered a working modular prototype. [MS2](../research/record/COG-MS-002-Results.md) demonstrated a shared core with separately trained English and Spanish components and successful individual replacements. That demonstration used controlled wording. It did not establish reliable first-attempt replacement or natural-language comprehension.

## MS3: independent component scaling

Starting from the integrated MS2 design, change the internal capacity of the reasoning core, an encoder or a decoder, one at a time. Keep the interface and all other component weights fixed. Train the changed component, not its partners. Compare smaller and larger replacements with a fresh same-size replacement so that ordinary refit variation is visible. Report any need for partner retraining as a limitation, not an independent replacement success.

Measure task quality, compatibility, training work and data, inference latency, throughput and memory. Distinguish equal training exposure from equal compute. Use those measurements to choose practical component sizes, not to assume that larger is better. [13C](../research/record/COG-EXP-013C.md) changed core capacity behind fixed structured endpoints; [13C2](../research/record/COG-EXP-013C2.md) changed interface width. Neither measured the full integrated bilingual trade-off.

### Experiment 16 sequence

| Experiment | Question | Test |
| --- | --- | --- |
| 16A · Core | What does a larger or smaller reasoning core buy? | Start with the controlled MS2 tasks and frozen language components. |
| 16B · Encoder | How does encoder size affect understanding? | Introduce short, naturally phrased passages and questions, including paraphrases. |
| 16C · Decoder | How does decoder size affect expression? | Compare meaning and fluency when rendering the same answers in natural English and Spanish. |
| 16D · Composition | Do the measured benefits survive assembly? | Combine selected sizes and check compatibility without joint retraining. |

Introduce natural language progressively, but keep the examples and frozen partners identical across sizes within each comparison. Report natural-language results separately from the controlled baseline.

**Historical MS3 note.** The [16D composition study](../experiments/cognition-16d.md)
recorded a baseline for MS4 without joint retraining. Compatibility on bounded
synthetic tasks does not establish general reading comprehension.

### Open research question: linguistic diversity

At fixed encoder size and training exposure, does seeing more ways to express the same facts and questions improve bilingual accuracy on **new sentence constructions**, compared with more repetitions of a few constructions? [16B](../experiments/cognition-16b.md) varied width, not linguistic diversity, so it cannot establish the cause of any phrasing gap.

In a future study, vary the number and variety of constructions while keeping the facts, vocabulary coverage, question count and frozen partners matched. Test on fresh, independently authored wording. Separate question-only changes from changes to both passage and question, and check familiar wording for regressions. This remains an open question for MS4.

## MS4: first useful model — bilingual reading comprehension

**Original objective, retained for comparison.** The 21 December 2026 [decision](../research/record/COG-J-040.md) accepts the bounded demonstration for progression, not the independent reading requirement below. The investigations listed here describe the earlier plan; see [reported studies](../research/experiments.md) for outcomes.

**Adopted baseline: Bridge** (2,524,362 parameters). Use separate 128-wide English and Spanish encoders, the original shared MS2 reasoning core (width 256), and separate 64-wide English and Spanish decoders. Retain all three parent systems for comparisons.

Build an interactive reader. A person supplies a passage and asks a question in ordinary English or Spanish without having to learn a template. One shared reasoning core answers from the passage or indicates that the passage does not give enough information. The installed decoder determines the answer language, not the input language.

| Input encoder | Shared component | English decoder | Spanish decoder |
| --- | --- | --- | --- |
| English | Same reading core | English answer | Spanish answer |
| Spanish | Same reading core | English answer | Spanish answer |

For example, given “The library normally closes at six. On Friday it will close two hours early for repairs,” ask “Why is the library closing early on Friday?” The English decoder should produce an answer such as “For repairs”; the Spanish decoder, “Por reparaciones.” Asked who is doing the repairs, either should say the passage does not specify. Changing decoders should not require a new reasoning pass.

Demonstrate usefulness on unseen, naturally written passages and independently phrased questions. Check that answers follow changed evidence, that unsupported questions are handled honestly, and that meaning survives decoder changes. Report each direction separately. A controlled-template score alone cannot establish this milestone.

The priority is independent scaling followed by reading comprehension. Adding French, exhaustive partner combinations and optimizing a fixed total parameter split are not prerequisites. Keep the historical questions open rather than treating deferral as a result.

### First MS4 investigations (proposed)

- [17A · Language generalization](../experiments/cognition-17a.md) compares limited and varied wording on Bridge and a conventional bilingual Transformer.
- [17B · Semantic communication](../experiments/cognition-17b.md) tests whether independent decoders can recover new spellings, known concepts and supplied evidence statuses from the same slots.
- [17V · Vocabulary acquisition](../experiments/cognition-17v.md) separates learning new word meanings from spelling and construction diversity. Start with a feasibility audit before scaling beyond the current bank.

No individual pilot demonstrates reading comprehension. Their results inform passage encoding (17C), evidence-based reasoning (17D) and an independent reader demonstration (17E).

### Next MS4 investigations (proposed)

The [18 series](../experiments/cognition-18.md) starts by designing tests that distinguish meaning from word overlap, including negation and ambiguous words. Compare reusable interfaces against those tests, then check whether a second core can use the same frozen language modules before expanding vocabulary and connected passages. The [17D specialist](../experiments/cognition-17d.md) is a reference, not a replacement for the MS4 acceptance test. Independent writers remain essential.

## MS5: interchangeable reasoning cores

Retain the MS4 English and Spanish encoders and decoders. Train three additional cores independently: general reasoning, general knowledge and conversation. Install one core at a time and test whether it can use the existing language components without retraining them. Preserve the reading core as the reference. Automatic routing and simultaneous use of multiple cores are separate questions.

The original design called for avoiding task-specific answer choices. In practice 17D emits only ten answer codes. [MS5 design](../research/ms5.md) therefore separates compatibility with the original language components from compatibility after redesign. Neither has been established for the three additional cores.
