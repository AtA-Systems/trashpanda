# MS5E.2 · When an earlier room changes the fifth assertion

**Retrospective, 2026-12-22. The [language gate](ms5e2-language.md) failed and remains closed.** This joint investigation with Antigravity used the original saved categorical predictions and historical training rows. No new inference, optimization, split, repair or gate. Antigravity proposed competing explanations and challenged the measured contrasts; the [offline audit](../../scripts/ms5e2_forensics.py) computed the counts, not an independent model replication.

## What changed in the wire

Compare all eight raw fields in each of the first six records with the **ordered** input facts before codec masking or multiset scoring. In 9,216 passages per start and language the only differences were seven positive-to-negative substitutions in record five in English 18002 and one place change in that same record. The seventh predicate was always zero; its masked payload is not evidence. No permutation, activated extra record or canonicalization artifact explains these errors. The model could still confuse sources internally.

In passage 1204 the model changed **purple notebook, attic, positive** to **purple notebook, basement, negative**. Sentence one asserts that notebook in the basement. Sentence two denies a purple calculator there and sentence six denies a gray notebook there. The new assertion is not a copy of any complete input record. It leaves a same-room contradiction in place of a two-room conflict. In 1156 and 1228 the lost conflict instead changed the answer; each was scored under two stores. Neither the four wrong outcomes nor the many masked errors are observations of a learned tool policy.

## Two contrasts that separate context from position

Passage indices and token offsets are zero-based, BOS at 0; sentences and records are numbered from one. In each pair the first three sentences all refer to one room. **Only that room noun differs**, at English token offsets 10, 22 and 34. Sentences four through six, positions, signs, key repetitions, room equality pattern and total length (71 tokens before padding) are identical within each pair.

| Wrong / exact | Earlier room: wrong → exact passage | Identical fifth assertion |
|---|---|---|
| 893 / 845 | bedroom → garage | gray notebook in the kitchen |
| 7901 / 7997 | basement → study | yellow notebook in the bedroom |

In each wrong passage the fifth assertion became a denial; both corresponding exact grids preserved it. **Local wording, absolute position and the sign pattern together cannot determine which passes.** The observations distinguish earlier lexical context even within the same structural pattern. They do not identify a causal token, attention path or confidence margin. The passages were observed in different batch rows, not rerun as randomized interventions. In both pairs the fifth key also has a negative, unlike the two answer-changing cases. Do not assume the same cause for all seven.

## What the counterexamples rule out

These are overlapping, outcome-selected slices, not independent tests. All seven failures are inside every row below. Counts are passages of English 18002, not queries or store versions.

| B passage condition | Wrong | Exact |
|---|---:|---:|
| All | 7 | 1,529 |
| Fifth assertion is a positive notebook | 7 | 185 |
| Also follows a positive in the same room | 7 | 65 |
| Fifth positive notebook and ordered signs `+--++-` | 7 | 41 |
| Same signs, fifth notebook token at offset 52 | 7 | 29 |
| Also four mentions of the noun notebook, across two keys | 7 | 17 |

The 24 in the last row cover only four unordered item triples, with 3/4, 3/8, 0/4 and 1/8 wrong. First-room failures/total: attic 1/3, basement 3/6, bedroom 1/6, garage 0/3, kitchen 2/4 and study 0/2. Every implicated first room also occurs in a success. The first three rooms need not all coincide outside the two displayed contrasts. Four failures affected a key with one positive and one negative, three a key with two positives. Sentence six shared the target room in four and differed in three. Neither role nor a following same-room negative is required.

`notebook` and `not` are distinct, single English tokens (735 and 332). The literal substring is not a shared negation token. Of 78 B passages with a fifth positive notebook at offset 52, 71 passed. No other edit family placed that positive noun there. All seven have exact S controls with identical final three sentences, **but at offset 53**. Earlier room assignments as well as signs can differ. The corresponding B twins and reversed passages all passed; neither comparison isolates position. A positional vulnerability interacting with other content remains possible.

## Was the pattern missing from training?

No at the broad level. The [historical receipt](ms5e1-history.json) pins the ordered 20,000 location rows; [B.2](../../scripts/ms5b2_prepare.py) replaced comparisons, not these rows. Count one stream, not repeated exposures as new examples. Among 10,000 six-fact rows, 5,002 have the B-type three-positive structure and 4,998 the S-type two-positive structure. These are generator geometries, not exact E.2 texts. The sign sequence `+--++-` occurs 247 times, 12 with notebook positive in sentence five. The erroneous output sign sequence `+--+--` occurs 335 times. Neither frequency diagnoses a learned counting strategy.

At offset 52 only 11 training passages have notebook as the fifth noun: four positive, seven negative. Requiring the first four signs `+--+` leaves **one negative and zero positives**. That sounds suggestive, but all 17 correct passages in the narrow 24 share the same sparse cell as the seven failures. Adding first room, fifth room and fifth color yields zero historical matches of either sign for every one of the 24. This finer comparison cannot explain their differences. Post-hoc conditioning makes empty cells easy to find.

## Joint assessment and next question

Antigravity proposed slot exchange, positional misalignment, polarity-frequency bias and cross-sentence interference. The record check excludes exchange as the observed output; the paired contrasts reject a position/sign-only account. We do **not** infer attention bleed, near-tied logits or a learned lexical rule. [Contextual encoding precedes record readout](../../scripts/s18b_model.py); finding a bad output field does not locate the internal defect. No logits were saved. The [singleton findings](ms5e0-review.md) concern an extra active predicate, not a sign substitution at constant cardinality. Preserve both under COG-RQ-024, not as a single established mechanism.

**Recommended, not authorized:** preregister a separate frozen-encoder contrast on retired materials. Cross the earlier room independently with the focal room and noun, holding the last three sentences and token widths fixed within room pairs. Include both key roles, non-notebook controls and successful contexts. Separately vary sentence order and token offsets with matched meanings where the vocabulary permits; audit which factors are actually separable before running. Retain ordered raw fields, polarity and place logit margins, batch controls, all starts and languages, exact evidence and answer consequences. Treat old examples as anchors, not fresh confirmation. Test exposure causally only in a separate training study. This would investigate the error, not reopen E.2.

## Reproduction

[Receipt with all 36 contexts and seven contrasts](ms5e2-forensics.json) · [Regression checks](../../tests/test_ms5e2_forensics.py) · [Original evidence](ms5e2-language.json.gz). From the repository root in the project environment:

```sh
PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -B -m scripts.ms5e2_forensics
```

The default command checks four archived hashes, the panel, English token IDs, ordered historical rows and the byte-identical receipt on CPU. It needs no checkpoint, local controller or external service. No stochastic sampling or compute allocation. In the receipt, `nearest` minimizes token differences among exact passages with the same fifth assertion and unpadded length, breaking ties by passage index. `first_room` refers only to sentence one. Absent count keys mean zero.
