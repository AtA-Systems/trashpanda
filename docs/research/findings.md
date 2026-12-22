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

[MS5C.1](../../reports/cognition/ms5c1.md) trained direct-evidence readers without changing the language components. The selected cores retained familiar skills, but all three missed the direct-reversal floor on supplied fields. The strongest start still missed five required pairs. [Decision 048](record/COG-J-048.md).

[MS5C.2](../../reports/cognition/ms5c2.md) extended training to 200k. On supplied fields, learning-rate decay beat fixed rate by 88 comparison pairs across three starts. No fit met the stability criterion. [Decision 049](record/COG-J-049.md).

[MS5C.4](../../reports/cognition/ms5c4.md) qualified the equality reader on all three starts behind frozen bilingual partners under amended standalone and distractor gates. All four routes succeeded together on 1,789/1,794 comparison pairs across starts. [Decision 052](record/COG-J-052.md).

[MS5D](../../reports/cognition/ms5d.md) passed the reversible reading versus two-hop inference swap on 318/320, 320/320 and 318/320 paired assignments. The same 316 passed for all three starts. All four failures were unsupported assertions on disconnected edits. These results do not distinguish general composition from template-specific strategies. [Decision 053](record/COG-J-053.md).

## Potential papers

### When a second fact appears

**Paper candidate · 22 December 2026.** [MS5E.0](../../reports/cognition/ms5e0.md) found that the Spanish encoders could preserve the only stated location while inventing another. Exact extraction, answer accuracy and the need for external evidence diverged. A cyclic test missed all false room answers on one start; crossing the saved questions and passages exposed seven. The [review and research design](../../reports/cognition/ms5e0-review.md) preserves the error taxonomy, rival explanations, examples and replication controls. [Decision 054](record/COG-J-054.md) · [COG-RQ-024](record/Cognition-Questions.md). This is not evidence of a general Spanish-language deficit or observed tool misuse.

**Follow-up:** [MS5E.0b](../../reports/cognition/ms5e0b.md) also found the error in English on one start. On positive Spanish singleton passages, 18002 had 0/128 exact grids but 2,048/2,048 correct symbolic lookups. All 71 well-typed inventions involved keys outside the 16 queried combinations. Report representation fidelity and query coverage alongside answer accuracy. Both tested orders and the six-fact support swaps passed on every language/start. [Decision 055](record/COG-J-055.md).

### Can explicit equality make a small reader more reliable on unfamiliar name pairs?

**Revisit for mechanism controls · 22 December 2026.** In [MS5C.3](../../reports/cognition/ms5c3.md), adding explicit field-to-query matches improved all three starts. At 200k updates the reader solved 1,726/1,728 comparison pairs, versus 1,539 for the original and 1,544 for rebalanced practice. Only the equality readers met the late stability rule (3/3). The three starts shared 576 assignments. [Decision 051](record/COG-J-051.md) chose C for qualification, not deployment.

**Before attributing the gain to equality:** compare against a parameter-matched control without explicit matches, vary comparison exposure independently of familiar-task name co-occurrence, and replicate on fresh assignments and seeds. C.3 used supplied fields. [C.4](../../reports/cognition/ms5c4.md) separately qualified the selected reader on bilingual inputs. [MS5D](../../reports/cognition/ms5d.md) demonstrated a bounded swap, not the mechanism behind the equality gain. [Evidence and code](evidence/ms5.md) · [Earlier schedule comparison](../../reports/cognition/ms5c2.md).

## What hasn't been measured

There is no validated desktop-versus-frontier result here. A fair [Closet Computer Test](roadmap.md#the-closet-computer-test) needs a present-day baseline, whole-system resource accounting and comparable tasks. Parameter count alone cannot answer it.

[Milestone decision](record/COG-J-032.md) · [Study catalogue](experiments.md) · [Reproduction guide](reproduce.md)
