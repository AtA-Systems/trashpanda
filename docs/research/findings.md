# Findings and limits

**What can we swap without training the whole system again?** Some language components, on controlled tasks. Here are the tests that put boundaries on that answer. The evidence links open frozen research records, not live runs.

| Question | Observation | Limit |
| --- | --- | --- |
| Can components learn separately? | In [study 1](record/COG-EXP-001.md), 25 encoder/decoder combinations using the same anchors worked, with accuracy from 95.21% to 99.98%. | These were noisy pairs of bits. Compatible did not mean equally accurate. |
| Is the language encoder the only bottleneck? | [12B](record/COG-EXP-012B.md) found 20/576 structured fork pairs both correct, even with the encoder bypassed. | Both graph types were unfamiliar. See [why the original test was misleading](understand.md). |
| Can English and Spanish share a frozen core? | [13D](record/COG-EXP-013D.md) passed on familiar templates for four symbolic tasks. | Alternate wording failed. This is not ordinary bilingual comprehension. |
| Is independent training cheaper? | In [14B/C](../../historical/reports/cognition/e14pc/README.md) the independent system cleared engineering thresholds at matched compute but not matched exposure. | Neither formal comparison established non-inferiority. The evidence doesn't identify a universal winner. |
| Can we trust a new encoder on its first try? | [14F](../../historical/reports/cognition/e14f/results.md) got 40,820/40,960 paired outcomes right. Nine of ten encoders certified. | **Failed.** One English encoder violated four cell limits. The aggregate hides that failure. |
| Can we repair it? | In [14G](../../historical/reports/cognition/e14g/README.md), substituting one payload recovered 332 prior validation breaks but introduced two new errors. | No qualifying short learned repair. [14H](../../historical/reports/cognition/e14h/README.md) missed exact replay in all 15 terminal records, so it could not advance formally. |

## What changed after MS2?

- **Transfer is not guaranteed.** In the [retrospective 15 record](record/COG-EXP-015.md), perfect French primitive scores did not transfer to the joint task. A direct control also failed. The interrupted mixed study did not answer the question.
- **Independent scaling worked within a narrow scope.** [16D](record/COG-EXP-016D.md) assembled Bridge with 2,524,362 installed parameters, without joint training. It passed the selection rule on familiar tasks, not an independent test. [MS3 decision](record/COG-J-033.md).
- **Correct wording matters.** [17A](record/COG-EXP-017A.md) improved full-rewrite accuracy from 10.82% to 28.58% with more varied training. [17D](record/COG-EXP-017D.md) made one shared-input error on a narrower task with explicit equality features. Neither demonstrated ordinary reading. [Decision](record/COG-J-034.md).
- **The passage is a major source of error.** On [18B development data](record/COG-EXP-018B.md), replacing the categorical reader's facts with correct facts raised paired core accuracy from 16.46% to 80.83%. The [confirmation bank](record/COG-EXP-018A.md) remains sealed. [Decision](record/COG-J-035.md).
- **Two predicted improvements failed.** Enforcing token links in [18X](record/COG-EXP-018X.md) and adding worlds at fixed exposure in [18Y](record/COG-EXP-018Y.md) both hurt their primary locked contrasts. These studies have different banks and denominators. [Decision](record/COG-J-036.md).
- **Capacity and compute give different answers.** The [18Z benchmark](record/COG-EXP-018ZB.md) measured speed, not quality. At validation-selected checkpoints [18Z](record/COG-EXP-018Z.md) improved paired fact extraction from 32.34% to 37.76% with width. Small led at equal counted work. [Decision](record/COG-J-037.md) · [Check the counts](evidence/18z.md).

We [accepted the bounded reader for progression](record/COG-MS-004-Results.md) to [MS5](ms5.md). That decision adds no new measurements. The reading pilots were synthetic. English and Spanish agreement can conceal a wrong answer. No score here substitutes for independent writers, human meaning judgments or a fresh confirmation test. Whether the main limit is capacity, linguistic experience or the interface [remains open](record/COG-J-038.md).

## MS5 preflight

[MS5A](../../reports/cognition/ms5a.md) found two independent limits: neither 18B encoder preserved all premises in multi-comparison passages, and the installed core never abstained on indirect comparisons with correct records. All tested meanings decoded correctly. [No new core was fitted](record/COG-J-042.md).

[MS5B.1](../../reports/cognition/ms5b1.md) recovered comparison premises with the same weights and changed inference, but every language and start lost familiar reading capabilities. [Decision 043](record/COG-J-043.md).

[MS5B.2](../../reports/cognition/ms5b2.md) recovered 95.4% of the designated paired readings with directed chains in education and 95.6% without. Both arms failed the per-start requirements. This is premise extraction, not learned reasoning. [Decision 044](record/COG-J-044.md).

[MS5B.2A](../../reports/cognition/ms5b2a.md) confirmed that equivalent wording changed how many records some encoders returned. Both English 18002 fits overcounted every all-younger triple but no equivalent all-older triple. Correct record counts did not guarantee correct premises.

[MS5B.2B](../../reports/cognition/ms5b2b.md) reproduced all six 5k C fits exactly. Repeating the same inputs to 50k raised macro joint extraction from 94.84% to 99.58%; validation selection reached 99.96%. Both policies passed across starts and languages, but only two fits were stable over the last ten checks. The selected encoders preserved every confirmation comparison pair; the frozen reader still failed indirect abstention. [Decision 046](record/COG-J-046.md).

## What hasn't been measured

There is no validated desktop-versus-frontier result here. A fair [Closet Computer Test](roadmap.md#the-closet-computer-test) needs a present-day baseline, whole-system resource accounting and comparable tasks. Parameter count alone cannot answer it.

[Milestone decision](record/COG-J-032.md) · [Study catalogue](experiments.md) · [Reproduction guide](reproduce.md)
