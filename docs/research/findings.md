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

## What hasn't been measured

There is no validated desktop-versus-frontier result here. A fair [Closet Computer Test](roadmap.md#the-closet-computer-test) needs a present-day baseline, whole-system resource accounting and comparable tasks. Parameter count alone cannot answer it.

[Milestone decision](record/COG-J-032.md) · [Study catalogue](experiments.md) · [Reproduction guide](reproduce.md)
