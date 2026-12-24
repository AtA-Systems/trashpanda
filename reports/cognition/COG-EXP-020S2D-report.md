# Which pretrained readers are worth testing further?

Owner: [COG-EXP-020S2D](../../docs/research/record/COG-EXP-020S2D.md) · 24 December 2026 · [Protocol](../../docs/experiments/COG-EXP-020S2D-protocol.md) · [Replay](../../docs/research/evidence/COG-EXP-020S2D-evidence.md)

**mDeBERTa passed the bilingual screen. MiniLM passed in English at about one eighth the loaded parameter count.** Spanish BNE extracted every supported value but failed the abstention screen. Keep technical performance distinct from licensing. These are small constructed tests, not independent evidence of general comprehension.

## What the native QA heads returned

For the eight fact scenarios, each complete family requires both questions right before and after swapping the two facts. For values, each language has 32 invented-name, 32 quantity and 32 date questions with support and 96 paired unsupported questions. Even after support is removed the name and both answer options remain in the passage.

| Model | Language | Swaps exact /32 | Complete /8 | Supported /96 | Abstained /96 | Screen |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| MiniLM | EN | 25 | 6 | 96 | 83 | Pass |
| BNE | ES | 27 | 6 | 96 | 24 | Fail |
| mDeBERTa | EN | 32 | 8 | 96 | 96 | Pass |
| mDeBERTa | ES | 28 | 7 | 96 | 96 | Pass |

Each cell below gives correct abstentions out of 32 and complete families out of eight (all four answers and four abstentions correct). All supported scores were 32/32 within each class.

| Model | Names | Quantities | Dates |
| --- | ---: | ---: | ---: |
| MiniLM EN | 32 / 8 | 19 / 2 | 32 / 8 |
| BNE ES | 3 / 0 | 0 / 0 | 21 / 1 |
| mDeBERTa EN | 32 / 8 | 32 / 8 | 32 / 8 |
| mDeBERTa ES | 32 / 8 | 32 / 8 | 32 / 8 |

Error audit: all 16 strict swap misses across the four evaluations included the intended value with extra words, such as “by train” versus “train” or “la caja” versus “caja”. No scores were changed. The earlier writers faced forced suffix choices, not extractive QA. Do not interpret their scores as a matched comparison.

## What can be read from frozen passage states?

No question was supplied here. Each cell gives **items correct out of 108 / complete triples out of 36** on the [original diagnostic](../../docs/research/record/COG-J-077.md). A separate, identically configured linear classifier was fitted for each task and model-language combination, not the encoder. The probe receives marked spans and chooses between known alternatives. Native QA must locate the span itself.

| Model | Agent | Negation | Pronoun reference | Shuffled complete triples (same order) |
| --- | ---: | ---: | ---: | --- |
| MiniLM EN | 101 / 29 | 106 / 34 | 90 / 23 | 2, 0, 0 |
| BNE ES | 88 / 20 | 101 / 29 | 85 / 20 | 0, 0, 0 |
| mDeBERTa EN | 104 / 32 | 108 / 36 | 106 / 35 | 0, 0, 2 |
| mDeBERTa ES | 107 / 35 | 108 / 36 | 106 / 34 | 4, 0, 9 |
| Scratch EN seed 23, step 8485 | 51 / 1 | 102 / 30 | 51 / 1 | 0, 0, 0 |

The [scratch result](COG-EXP-020S2C-report.md#intermediate-english-reader) used the same English families. The [original baselines](COG-EXP-020S2-report.md#constructed-reader-diagnostic) had zero complete triples for position and spelling. Across three scratch seeds (108 triples per language per task), untrained → step 610 totals were EN agent 0 → 1, reference 5 → 0; ES agent 0 → 2, reference 0 → 7. Untrained negation already reached 89/108 EN and 62/108 ES. Role and reference results are more informative than negation. Even the shuffled Spanish mDeBERTa reference readout got 9/36; one permutation is not a null distribution.

## Why the distinction matters

Native QA on the same passages, now with a question, scored as exact items / complete triples:

| Model | Agent | Pronoun reference |
| --- | ---: | ---: |
| MiniLM EN | 107 / 35 | 102 / 31 |
| BNE ES | 55 / 11 | 9 / 0 |
| mDeBERTa EN | 58 / 8 | 25 / 0 |
| mDeBERTa ES | 78 / 8 | 18 / 0 |

“Sara and Hugo met at noon. She waved.” Asked “Who waved?”, MiniLM returned “Sara”; mDeBERTa returned “Sara and Hugo”. Across 108 English reference questions, mDeBERTa returned both names 83 times. In Spanish it returned a bare pronoun 40 times and both names 50 times. This is not just abstention: forcing a non-null span did not improve any supported exact count.

The frozen readout can recover useful distinctions that the native span selector does not reliably express. The tasks differ in question conditioning, marked spans, supervision and target space; the gap cannot be attributed to the QA head alone. The next uncertainty is extraction **without annotated spans** on unfamiliar, adjudicated prose, not whether the original probe can ever score above its controls.

## Scope and cost

All backbones and QA heads remained frozen. No LoRA, GPU or new corpus. One CPU process per model, two threads, 11:42:22–11:50:15 UTC. Timed model runs include file verification, loading, linear fits and evaluation; mDeBERTa covers twice the routes, so these are not serving benchmarks.

| Checkpoint | Loaded parameters | Seconds | Card license |
| --- | ---: | ---: | --- |
| [MiniLM](https://huggingface.co/deepset/minilm-uncased-squad2) | 33,212,930 | 46.71 | CC BY 4.0 |
| [BNE](https://huggingface.co/somosnlp-hackathon-2022/roberta-base-bne-squad2-es) | 124,054,274 | 92.28 | Unspecified |
| [mDeBERTa](https://huggingface.co/timpal0l/mdeberta-v3-base-squad2) | 278,220,290 | 325.00 | MIT |

Names, assumed pronoun genders, small vocabularies, answer formats and sentence templates permit shortcuts. “Invented” does not guarantee absence from pretraining. Paired prompts are dependent. No real-document qualification, cross-language answer generation, independently swappable interface or core reasoning was tested.
