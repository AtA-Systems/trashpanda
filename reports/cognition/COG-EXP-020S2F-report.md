# MS6 S2F · Two different failures behind repeated answers

Owner: [COG-EXP-020S2F](../../docs/research/record/COG-EXP-020S2F.md)

**The original receiver could answer many familiar role, negation and reference questions, but struggled with rewording. Quantity and date binding failed even on the examples used to train it.** Removing fixed attention biases did not resolve either problem. This one-seed follow-up diagnoses [S2E](COG-EXP-020S2E-report.md), not fresh qualification.

## Two questions per supported passage

A pair is correct only if both answers are right. Each original, swap and paraphrase has two different supported answers. The same held-out passages and options were used twice, changing only question wording. “Fit” means training examples evaluated after the final update. “Other” groups sender/recipient, negation and pronoun reference. Scores below use the original full-state receiver.

| Language | Questions | Other pairs correct | Quantity + date pairs correct | Same response on quantity + date |
| --- | --- | ---: | ---: | ---: |
| EN | Fit | 324/360 | 2/240 | 233/240 |
| EN | Held-out, familiar wording | 104/144 | 3/96 | 92/96 |
| EN | Held-out, new wording | 20/144 | 5/96 | 85/96 |
| ES | Fit | 345/360 | 5/240 | 226/240 |
| ES | Held-out, familiar wording | 102/144 | 3/96 | 90/96 |
| ES | Held-out, new wording | 28/144 | 3/96 | 88/96 |

The familiar-to-new wording drop on the first three tasks was **58.3 percentage points EN and 51.4 ES**. This isolates sensitivity to the particular rewordings used, not unseen language generally. Even on fit, the receiver correctly chose both quantities on 0/120 English and 2/120 Spanish passages, and both dates on 2/120 and 3/120. More familiar wording cannot explain away those failures. The value questions change the requested name, whereas the other tasks change the action or role. They also have different answer types, so the contrast cannot locate the entire problem in the question.

## Removing the fixed attention bias

“Off” removes only the additive similarity bias, not learned attention or the final similarity features. The original setup reproduced all 16 epoch losses and all 800 S2E seed-11 test decisions in each language. Counts below are original → off. Denominators for fit / held-out respectively: pairs and identical responses 600 / 240, all decisions 2,000 / 800, six-answer families 200 / 80, abstentions and retained support each 400 / 160.

| Language, wording | Both correct | Same response | All decisions correct (count) | Six-answer families | Correct abstentions | Retained answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EN fit | 326 → 313 | 267 → 281 | 1559 → 1528 | 95 → 78 | 400 → 356 | 240 → 265 |
| EN familiar | 107 → 91 | 125 → 121 | 565 → 513 | 20 → 16 | 160 → 146 | 66 → 62 |
| EN new | 25 → 29 | 203 → 194 | 414 → 416 | 0 → 0 | 122 → 124 | 39 → 36 |
| ES fit | 350 → 319 | 238 → 252 | 1577 → 1510 | 106 → 86 | 400 → 362 | 239 → 258 |
| ES familiar | 105 → 96 | 109 → 119 | 538 → 531 | 24 → 17 | 160 → 147 | 59 → 73 |
| ES new | 31 → 42 | 162 → 179 | 370 → 423 | 1 → 4 | 121 → 128 | 25 → 32 |

Pair counts increased modestly on new wording but fell on familiar wording and fit in both languages. English retained support fell on both held-out variants. With the bias off, quantity and date fit pairs were still only 4/240 EN and 6/240 ES. The ablation did not meet the [protocol’s consistency criterion](../../docs/experiments/COG-EXP-020S2F-protocol.md).

## Did the averaged questions lose the name?

No paired vectors were exactly identical. Mean cosine for the two questions ranged from 0.944 to 0.982 across language, wording and value task. High similarity by itself does not prove the names are inaccessible. We compared each question directly to standalone name vectors, with no fitting. Each row combines 32 quantity and 32 date questions using the same 32 names.

| Language, wording | Correct name closer than partner (/64) | Correct nearest of 32 (/64) |
| --- | ---: | ---: |
| EN familiar | 37 | 3 |
| EN new | 35 | 3 |
| ES familiar | 38 | 3 |
| ES new | 35 | 3 |

Uniform guessing gives 32 and 2 in expectation. The shared names and templates make these dependent observations. Direct cosine matching was weak; it is not a test of every possible decoder. No unpooled question comparison was run. We cannot attribute the problem specifically to averaging, insufficient optimization, the passage, the option representation or missing reasoning steps.

**Decision:** Do not scale the receiver or introduce compression on this evidence. A narrow next check would compare pooled and token-level question representations for identifying the requested entity independently of retrieving a value. Keep the passages, options and supervision fixed for any subsequent binding comparison. No further run is part of this result.

## Reproduction

24 December 2026, 245.74 seconds of a 30-minute CPU budget, x86-64, two Torch threads, no GPU, no restart. Python 3.12.3, Torch 2.15.0+cpu, Transformers 5.27.0. Frozen code `f9b23a3`. Seed 11, four matched 209,345-parameter receivers, 512 updates each. The frozen S2D mDeBERTa model encoded only 64 additional questions per language. No new passage encoding, adapter or core training. Exact source cache hashes are required for historical replay; different serialization or library versions may not reproduce them. Independent verification of published predictions needs neither reader nor caches.

```sh
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Historical reproduction only: S2E cache directory, pinned mde directory, new output path
python -m scripts.ms6_s2f --run "$S2E" "$MDE_DIR" "$OUT"
# Verify the published receipt without training
python -m scripts.ms6_s2f
```

[Receipt](COG-EXP-020S2F.json) contains paired predictions in S2E generator order, losses, question geometry, timings and versions. The verifier prints correct items, six-answer families, repeated responses, correct abstentions, retained answers and correct supported pairs, in that order. Fit and both assessment variants reuse patterns and entities within their own split. This analysis used one deliberately matched seed after seeing S2E; it does not estimate variability across seeds.
