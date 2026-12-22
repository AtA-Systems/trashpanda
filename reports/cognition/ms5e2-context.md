# MS5E.2 · Earlier rooms and repeated nouns

[Protocol](../../docs/experiments/cognition-ms5e2-context.md) · [Original seven failures](ms5e2-forensics.md) · [Collector](../../scripts/ms5e2_context.py) · [Reducer](../../scripts/ms5e2_context_report.py) · [Counts](ms5e2-context.json) · [Raw observations](ms5e2-context.json.gz)

**Every wrong passage had a change in record five and nowhere else.** When the target moved from fifth to fourth in English 18002, its sign became correct in all 53 affected cases. But in 48 of those passages the assertion moved *into* fifth place was now wrong. This is evidence for a position-sensitive failure dependent on context, not proof that an internal slot is defective. The [original gate](ms5e2-language.md) remains failed.

## Results by frozen encoder

| Start | Input | Wrong passages / 6,768 | Wrong field in record five | Changed local answers / 20,304 | Changed need for lookup |
|---|---|---:|---|---:|---:|
| 18001 | EN | 13 | object | 0 | 0 |
| 18001 | ES | 0 | — | 0 | 0 |
| 18002 | EN | 117 | 114 polarity, 6 room, 3 both | 113 | 61 |
| 18002 | ES | 48 | room | 30 | 0 |
| 18003 | EN | 0 | — | 0 | 0 |
| 18003 | ES | 0 | — | 0 | 0 |

English 18002 reproduced all seven known failures and had 110 more on additional passages. Every sign error turned a positive into a denial. All six room substitutions changed attic to basement. Of the 113 changed local answers, 61 went from a room to missing (the reference would now request external evidence), and 52 went from conflict to a room. **No tool policy ran.**

Spanish 18002 changed basement to kitchen 39 times and to study nine times. This introduced 24 conflicts and erased six. English 18001 replaced towel with the person label `Pilar` 12 times and with magazine once. This corrupted negative evidence without changing any of the three supplied-key answers. The underlying mechanism need not be shared across fields or with [extra predicates on singleton inputs](ms5e0-review.md).

## Did earlier context matter?

Only English 18002 showed target sign disagreements in the fixed-ending comparison: **36/1,160 pairs**, involving 19 distinct wrong passages. Neither member was an old passage in 26 pairs. All 36 had the target fifth and both keys using notebook. Other English cells had 0/1,160, Spanish cells 0/1,504 each. Different token widths give different pair counts. The median within-group range of the sign margin was 0.35 in English 18002, maximum 7.52 (192 groups). These are descriptive contrasts, not independent trials.

Example: in new rows 24 and 1212 the gray notebook is asserted to be in the garage in sentence five. The first three room mentions change from study to bedroom; nothing else changes. The positive-minus-negative margin goes from +2.05 to −1.71. Row 1428 uses basement and scores −4.86. The same ending can therefore receive opposite interpretations without moving its tokens. In the original 7901/7997 pair the margins were −2.78/+4.31. The original 1204 also had a negative place margin (−0.28); 1228 retained its correct room by +0.05 against the alternative.

## Where did the error go?

Antigravity challenged the distinction between a **moving target** and the **whole passage**. The locked reducer's `sign`, `place`, margins and `paired` fields follow the target. `wrong` covers the entire multiset. In a separate [post-hoc audit](../../scripts/ms5e2_context_pairs.py) we checked all raw fields and the empty seventh predicate; every difference in active records was confined to record five. This makes ordered and multiset error counts agree here. The [paired receipt](ms5e2-context-pairs.json) retains every failure and all transitions including correct/correct. No new forward passes.

Whole-passage changes: **fixed / newly wrong / wrong both ways**. Each position or prefix contrast has 2,256 pairs; changing both nouns together has 1,692. Unlisted cells have no errors.

| Change | EN 18001 | EN 18002 | ES 18002 |
|---|---:|---:|---:|
| Target 5 → 4 | 0 / 0 / 0 | 5 / 13 / 48 | 0 / 0 / 6 |
| Target 5 → 3 | 0 / 13 / 0 | 51 / 1 / 2 | 0 / 30 / 6 |
| Swap 1 and 2 | 0 / 13 / 0 | 117 / 0 / 0 | 1 / 6 / 20 |
| Swap 1 and 6 | 0 / 0 / 0 | 117 / 0 / 0 | 20 / 0 / 1 |
| Rename both notebook keys to the same alternate noun | 0 / 6 / 0 | 116 / 0 / 0 | 16 / 1 / 5 |

The 5 → 4 swap took English 18002 from 53 to 61 wrong passages despite eliminating the moved target's sign errors. The 61 now involve 37 calculator and 24 notebook assertions. All 114 sign substitutions occurred with both notebook keys and the original prefix order, but the fifth noun need not itself be notebook. Moving the target to third also moved a negative into fifth; those are not matched positive assertions. Swapping 1 and 2 preserves the target offset but changes multiple aspects of its context. Neither that order nor renaming is a general repair.

**Decision.** Keep the frozen partners and their failures intact. Close this descriptive diagnostic. If pursuing a mechanism, separate sentence location, absolute token position and output record assignment in a new encoder study. The current task couples textual and output position, and target margins were not recorded for the displaced fifth assertion when the target moved. No claim about a specific attention head, training cause, general language reliability or tool qualification follows.

## Reading the contrasts

This is a separate diagnostic on selected problem contexts, **not** a second attempt at the [failed language gate](ms5e2-language.md). The original gate and all starts stand. All keys are retired. Of 6,768 passages per encoder, 24 coincide with the original panel and 6,744 are additional combinations of familiar material. The four frames derive from the same observed errors; the combinations are not independent samples of natural language.

For a target assertion such as “the gray notebook is in the kitchen,” we measured the raw score for positive minus negative **before** choosing a label. A negative value favors a denial. For place we measured the target room minus the other room. These differences are not calibrated confidence estimates or directly comparable across independently trained models. All categorical fields and the margins against the strongest competing label are retained. Reference answer changes use three supplied keys per passage, not learned question recognition, tool requests or decoded text.

The main room comparison fixes the last three sentences, their token offsets, object assignments, target position and focal room in frames 893 and 7901. Only the three mentions of an earlier room vary. Room names of different token widths are never compared in this contrast. Groups need at least two eligible earlier rooms. Each pair is counted once within a group; one wrong passage can affect multiple pairs. The other two frames include the earlier room in sentence six, so they are not evidence from a fixed ending.

## Run and review

2026-12-22, one local CPU run, Intel Core i9-10900KF (x86_64), two Torch threads, Python 3.12.3, Torch 2.15.0+cpu, tokenizers 0.23.3. Deterministic FP32, fixed starts 18001–18003, no stochastic panel sampling. **149.361 s / 600 s** for observation and per-cell writes, excluding setup, compression and analysis. No retries, allocation or model changes. The initial preflight width check stopped before any inference; the published protocol records the amendment. All six logs, freeze and start marker matched the archive.

Nine old anchor grids matched in each cell. Both control batches per encoder matched main IDs and all four saved margins exactly on the 64 control rows, including English width 76 versus main 77. This excludes observed drift on the controls, not all possible batching effects. Antigravity reviewed design, code and results; these reviews were not independent inference replications.

- Freeze: `c4526f426bbfc62c9adbb6cd578a8d20e9d0012923c7fa561a26466846d88589`
- Raw SHA-256: `69233461021d8a8184c60b718ef3118d976edf8acc614eace7a047fcb1e35416`

## Reproduction

From a checkout with the project dependencies, use only the offline reducer:

```sh
PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -B -m scripts.ms5e2_context_report reports/cognition/ms5e2-context.json.gz reports/cognition/ms5e2-context.json
PYTHONPATH=.:src python -B -m scripts.ms5e2_context_pairs
```

[Preflight tests](../../tests/test_ms5e2_context.py) · [Independent suffix and margin checks](../../tests/test_replay_ms5e2_context.py). The portable archive stores raw grids followed by four logit differences per observation in protocol order. The first 6,768 rows per cell follow `panel()` order, then two 64-row controls. Use `prepare()` to recover inputs without weights. The receipt records frame, room pair, position, order and both noun assignments for each failure. Indices in this panel are not the original passage IDs.
