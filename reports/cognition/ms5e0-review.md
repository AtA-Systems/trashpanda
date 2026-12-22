# When a second fact appears · MS5E.0 retrospective review

**22 December 2026 · Paper candidate, not a manuscript.** [Original diagnostic](ms5e0.md) · [Saved grids](ms5e0.json) · [Offline audit](ms5e0-review.json) · [Replay](../../scripts/ms5e0_review.py). This is a post hoc analysis of the same observations, not a replication. Antigravity challenged the supplied design, code and observations in two exchanges. We checked its predictions against retained artifacts; it did not rerun the experiment.

## What went wrong?

For 32 distinct single affirmative Spanish passages per start the first slot was always exactly the stated fact. The only surplus was in slot two, always a positive `at` record. In the English counterparts there was no surplus. Split the extra records by strict duplicate of the fact, malformed object/color/room, or different but well-typed assertion. Count each passage once, not once per question.

| ES start | Only gold | Duplicate | Malformed | Unsupported but well-typed | Original false room /64 | Recombined false room /480 |
|---|---:|---:|---:|---:|---:|---:|
| 18001 | 0 | 1 | 4 | 27 | 2 | 16 |
| 18002 | 0 | 9 | 16 | 7 | 0 | 7 |
| 18003 | 4 | 6 | 0 | 22 | 6 | 22 |

In 18001 all four red-item bedroom inputs also produced a record with `the bedroom` as its **color**. In 18002 sixteen extra records had no room. In 18003 even plausible types were not a guarantee of grounding. Only the well-typed different records are counted as invented valid facts here. Duplicates are still multiset errors. Neither deduplication nor type validation repairs the fundamental failure. Discarding slot two would erase real evidence in other inputs.

## The audit itself had a blind spot

The original two cyclic distractors per passage missed all false local answers on 18002. Antigravity predicted a counterexample: ask about a key when the passage mentions a box. We crossed each saved passage grid with the other 15 saved question keys. This is justified for a **symbolic diagnostic** because the encoder reads passage and question independently; we also checked that repeated passage outputs and question fields were invariant. A red box in the kitchen then supported a red **key** in the kitchen on 18002. In 18001 the white backpack in the kitchen supported a white key in the **study**. These are [direct lookup](../../scripts/s18b_data.py) outputs, not generated text. No tool policy exists yet. The 480 combinations include the original 64 and share 32 passages and 16 questions; they do not constitute 480 independent observations or an estimate of deployment risk.

## Why might this happen?

The [C stream](../../scripts/ms5b2_prepare.py) used for [B.2B](../../docs/experiments/cognition-ms5b2b.md) repeats 5,000 batches ten times. Its per-pass field tensor SHA-256 `17591ad69acbfb467e6d6012111bfbc4584272053644655d944c773ed7cb7ed5` matches [B.2](ms5b2.json). Among 20,000 `at` questions, 10,000 had two facts and 10,000 had six. None had one. All two-fact location cases had one positive and one negative. The stream did include one-fact examples for `give` (5,000) and comparisons (2,500). A two-negative item occurs in a broader passage, not as a standalone two-fact training shape. These distinctions correct two initial review assumptions.

The [field loss](../../scripts/s18b_system.py) supervises only the predicate for an empty slot; the remaining fields are ignored because the codec masks them when the predicate is absent. In location training the second slot is never empty. An erroneous positive predicate can therefore expose unsupported fields. This is consistent with a task-specific expectation of two or more facts. It is not causal evidence: English shared those targets yet generalized on this probe. Lexical cues, token lengths, syntax, optimization, polarity and slot position remain confounded. Correct query and codec round-trips and the direction of the error argue against a simple label swap or a question leaking into passage extraction; they do not prove the absence of every artifact.

## Consequence for MS5 and the paper

False local support **could** suppress a needed call, but that downstream behavior was not observed. Conversely, a policy that calls whenever a key is absent would pass a test using only paired positive/negative records, without distinguishing mention from support. Require same-key contrasts where both passages mention the item but only one supports a room. Do not fabricate negatives, parse around the learned encoder or mask surplus slots. The original suggestion to proceed directly on paired forms is withdrawn pending [E.0b](../../docs/experiments/cognition-ms5e0b.md). Retire these probe keys. Preserve all starts, including apparently successful 18002.

For a causal paper, independently vary exposure to singleton location examples and to other singleton tasks under matched updates, lexical coverage and evidence budgets. Compare matched EN/ES surfaces, polarity and token-length controls, fresh keys, templates and independent initialization seeds. Record slot occupancy logits and field validity before canonicalization. Compare counterfactuals within passage, report uncertainty by passage and start, and measure real tool-call suppression separately only if a tool policy later exists. Distinguish increased coverage from an architectural effect. The present grids contain discrete predictions, not logits. [Research question 024](../../docs/research/record/Cognition-Questions.md).
