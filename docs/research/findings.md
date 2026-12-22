# Limits and negative results

The short version: components can compose on selected synthetic tasks, but these records do not establish a general quality or cost advantage. Changed wording can collapse performance, an aggregate pass can hide a component failure, and MS5B.2B qualified language-component extraction and retention without qualifying the installed reader or a core swap. Start with the [roadmap](roadmap.md), [MS5 milestone](milestones/ms05.md), and [reproduction guide](reproduce.md) for the progression, current boundary, and checks available to readers.

The evidence links below point to primary records and frozen or reproducible evidence. A controlled result does not widen the task beyond its protocol.

| Question | Recorded observation | Limit that remains |
| --- | --- | --- |
| Can components learn separately? | [COG-EXP-001](record/COG-EXP-001.md) exchanged 25 encoder/decoder combinations on noisy bit pairs, with accuracy from 95.21% to 99.98%. | Compatibility on a tiny symbolic task did not mean equal accuracy or broad interoperability. |
| Is the language encoder the only bottleneck? | [COG-EXP-012B](record/COG-EXP-012B.md) found 20/576 structured fork pairs both correct even with the encoder bypassed. | The graph types were unfamiliar and the original test was misleading; see [the analysis](understand.md). |
| Can English and Spanish share a frozen core? | [COG-EXP-013D](record/COG-EXP-013D.md) passed familiar symbolic templates. | Alternate wording failed. This is not ordinary bilingual comprehension. |
| Is independent training cheaper? | [COG-EXP-014](record/COG-EXP-014.md) recorded mixed resource trade-offs. | The comparison did not establish non-inferiority or a universal efficiency winner. |
| Can a new encoder be trusted on its first try? | The [14F substudy report](../../historical/reports/cognition/e14f/results.md) got 40,820/40,960 paired outcomes right and certified nine of ten encoders, but one encoder was outside its cell limits. | The aggregate hid one component's failure; first-attempt reliability was not established. |
| Can a failed component be repaired? | The [14G substudy report](../../historical/reports/cognition/e14g/README.md) recovered 332 prior validation breaks but introduced two new errors; the [14H substudy report](../../historical/reports/cognition/e14h/README.md) missed exact replay in all 15 terminal records. | No qualifying short learned repair was shown. |

## What changed after MS2?

- **Transfer is not guaranteed.** In the retrospective [COG-EXP-015](record/COG-EXP-015.md) record, perfect French primitive scores did not transfer to the joint task and a direct control also failed. The interrupted mixed study did not answer the question.
- **Independent scaling is narrow.** [COG-EXP-016D](record/COG-EXP-016D.md) assembled Bridge with 2,524,362 installed parameters without joint training and passed its selection rule on familiar tasks. [COG-J-033](record/COG-J-033.md) records why that is composition evidence, not a first-try or independent reliability guarantee.
- **Wording and evidence binding remain limits.** [COG-EXP-017A](record/COG-EXP-017A.md) improved full-rewrite accuracy from 10.82% to 28.58%, while [COG-EXP-017D](record/COG-EXP-017D.md) still made one shared-input error on a narrower task. Neither establishes ordinary reading; [COG-J-034](record/COG-J-034.md) keeps spelling, reference resolution and evidence judgments separate.
- **The passage can dominate the result.** On development data for [COG-EXP-018B](record/COG-EXP-018B.md), supplying correct fields raised paired core accuracy from 16.46% to 80.83%. The confirmation bank remains sealed and [COG-J-035](record/COG-J-035.md) does not treat the intervention as a reader qualification.
- **Predicted improvements failed their locked contrasts.** Token links in [COG-EXP-018X](record/COG-EXP-018X.md) and more situations at fixed exposure in [COG-EXP-018Y](record/COG-EXP-018Y.md) each hurt the primary contrast. Their banks and denominators differ; [COG-J-036](record/COG-J-036.md) keeps them separate.
- **Capacity and compute are different questions.** [COG-EXP-018ZB](record/COG-EXP-018ZB.md) measured throughput, while [COG-EXP-018Z](record/COG-EXP-018Z.md) improved paired fact extraction from 32.34% to 37.76% with width at selected checkpoints; Small led at equal counted work. [COG-J-037](record/COG-J-037.md) retained the smaller reader as the cost reference rather than inferring a capacity threshold; the [evidence check](evidence/18z.md) has the counts.

The [bounded reader decision](record/COG-MS-004-Results.md) allowed progression to [MS5](milestones/ms05.md); it added no measurements. The pilots were synthetic, and agreement between English and Spanish can conceal a wrong answer. No score here substitutes for independent writers, human meaning judgments or a fresh confirmation test. Whether the dominant limit is capacity, language experience or the interface remains open in [COG-J-038](record/COG-J-038.md).

## MS5 preflight

The MS5 preflight separated interface limits from core-training questions:

- [COG-EXP-019A](record/COG-EXP-019A.md) found that the original language components did not preserve every premise in multi-comparison passages, and the installed core did not abstain reliably on indirect comparisons. [COG-J-042](record/COG-J-042.md) therefore stopped fitting a new core.
- [COG-EXP-019B1](record/COG-EXP-019B1.md) recovered comparison premises by splitting sentences but lost familiar reading capabilities. [COG-J-043](record/COG-J-043.md) rejected global sentence splitting as a solution.
- [COG-EXP-019B2](record/COG-EXP-019B2.md) recovered 95.4% of designated paired readings with directed chains in education and 95.6% without, but neither arm cleared every per-start gate at the earlier budget. [COG-EXP-019B2A](record/COG-EXP-019B2A.md) showed that equivalent wording changes record counts without guaranteeing correct premises.
- [COG-EXP-019B2B](record/COG-EXP-019B2B.md) raised macro joint extraction from 94.84% to 99.58% when the same inputs were trained longer; validation selection reached 99.96%. Only two fits met the separate stability rule, and the frozen reader still failed indirect abstention. [COG-J-046](record/COG-J-046.md) keeps duration, selection and stability distinct.

## What hasn't been measured

There is no validated desktop-versus-frontier result here. A fair [Closet Computer Test](roadmap.md#the-closet-computer-test) needs a present-day baseline, whole-system resource accounting and comparable tasks. Parameter count alone cannot answer it. There is also no evidence here for a complete reading reference, core interchange, automatic routing, multiple cores working together, persistent memory, conversation, unseen-tool transfer or ordinary independent prose.

[Journal 046](record/COG-J-046.md) · [Study catalogue](experiments.md) · [Reproduction guide](reproduce.md)
