# MS6 S2E · The receiver often gave the same answer to different questions

Owner: [COG-EXP-020S2E](../../docs/research/record/COG-EXP-020S2E.md)

**Decision: do not start learned compression.** The independently trained receiver used some passage information, but even the full unmarked states did not support reliable answers when the question changed. Both languages missed the [predeclared gate](../../docs/experiments/COG-EXP-020S2E-protocol.md). This is a negative result for this receiver and training setup, not a finding that the frozen reader discards the facts.

## What changed from S2D

[S2D](COG-EXP-020S2D-report.md) supplied marked locations for the passage probe. Here the frozen mDeBERTa reader encoded each unmarked passage once before any question or candidate encoding. A separate 209,345-parameter receiver saw only those states, an independently encoded question and two separately encoded answer alternatives. It could choose either or abstain. No answer locations were supplied. This tests recognition, not generation or discovery of candidate strings.

Each language had 2,000 fit and 800 test decisions. Two questions per passage required different answers. To pass a contrast the receiver had to answer both questions on the original, an assignment swap and a paraphrase: six correct decisions. There were 16 held-out families per task and five tasks. Counts pool three fits of the **same 80 families**, not 240 independent examples. A separate pair of evidence removals tested whether the receiver could abstain on one question and still answer the other.

## What worked and what failed

| Fit → test | Passage | Correct decisions | Original + swap | All six | All ten incl. removals |
| --- | --- | ---: | ---: | ---: | ---: |
| EN → EN | Full | 1,263/2,400 | 18/240 | 4/240 (1.7%) | 0/240 |
| EN → EN | Mean | 1,318/2,400 | 26/240 | 9/240 (3.8%) | 5/240 |
| EN → EN | None | 964/2,400 | 0/240 | 0/240 | 0/240 |
| ES → ES | Full | 1,225/2,400 | 26/240 | 8/240 (3.3%) | 2/240 |
| ES → ES | Mean | 1,287/2,400 | 36/240 | 12/240 (5.0%) | 8/240 |
| ES → ES | None | 970/2,400 | 0/240 | 0/240 | 0/240 |
| EN → ES | Full | 1,118/2,400 | 0/240 | 0/240 | 0/240 |
| EN → ES | Mean | 1,158/2,400 | 2/240 | 0/240 | 0/240 |
| EN → ES | None | 972/2,400 | 0/240 | 0/240 | 0/240 |

Within-language full-state contrast counts ranged from 0–3/80 in English and 1–4/80 in Spanish across seeds; means ranged from 0–5 and 1–8. The small mean advantage is not evidence that averaging preserves meaning adequately. Permuting passage messages within families over ten permutations per fit reduced full-state item accuracy to 8,168/24,000 EN and 7,998/24,000 ES, and all-six success to 2/2,400 in each language. Mean permutations achieved 4/2,400 and 2/2,400. Fixed points were permitted. Question plus options alone cannot solve both sides of a reversal.

| All six by task | Roles | Negation | Reference | Quantity | Date |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full EN (each /48) | 1 | 1 | 2 | 0 | 0 |
| Mean EN (/48) | 0 | 6 | 3 | 0 | 0 |
| Full ES (/48) | 3 | 0 | 5 | 0 | 0 |
| Mean ES (/48) | 4 | 0 | 8 | 0 | 0 |
| Native joint QA EN (/16) | 2 | 0 | 0 | 16 | 16 |
| Native joint QA ES (/16) | 0 | 0 | 0 | 16 | 16 |

**Changing the question often did not change the decision.** A post-score count from the saved full-state predictions found identical responses (including paired abstentions) for 509/720 supported passage pairs in English and 488/720 in Spanish. For quantities and dates alone this was **259/288 EN and 255/288 ES**. These questions differ by the entity whose value is requested. The native head extracted the right value throughout those supported contrasts, but was weak elsewhere. It saw the question and passage together and had different supervision and output rules. This comparison cannot isolate the effect of separating the inputs.

**Missing evidence:** full states correctly abstained on 383/480 EN and 370/480 ES, but answered the still-supported companion correctly on only 101/480 in each language. In 295/480 EN and 255/480 ES removal pairs the receiver abstained on both. Mean results (abstain, retained) were 385 and 138 EN, 367 and 150 ES, each /480. Native joint QA had 71 and 105 EN, 58 and 106 ES, each /160; overall native exact decisions were 483/800 EN and 468/800 ES. Detecting a removal pattern is not equivalent to knowing which fact was removed.

## Interpretation and next decision

Full states failed to beat both controls on each task, missed the required ten-point lead over the mean, and fell below 50% retained support despite clearing the abstention threshold. English-trained receivers did not solve a complete contrast in Spanish. That transfer used a shared backbone, not interchangeable partners.

Before compressing anything, isolate whether **question identity survives the handoff**. A possible next diagnostic would keep the passage fixed and compare mean-pooled versus token-level questions under an otherwise matched receiver. Check binding on fit examples as well as disjoint names and wording. Do not assume this is the sole cause: option pooling, receiver capacity, optimization, limited templates and the reader itself remain alternatives. No follow-up run is part of S2E.

This is constructed bilingual data with recurring patterns, assumed name genders and shared entities across tasks. Some reference paraphrases add “also”; Spanish wording and implied recipients can affect interpretation. Alternatives are provided and the task types recur. Results do not qualify real prose, evidence localization, arbitrary questions, open answers or a common interface.

## Cost and reproduction

24 December 2026, 12:11:36–12:34:08 UTC, 1,352 s wall time against 7,200 s allowed. Local x86-64 CPU, two Torch threads, no GPU, no interruption or recovery. Python 3.12.3, Torch 2.15.0+cpu, Transformers 5.27.0, tokenizers 0.23.3, SafeTensors 0.8.0; S2D diagnostic imports use NumPy 2.3.5, SciPy 1.16.3 and scikit-learn 1.7.2. The frozen reader had 278,220,290 parameters including its native head. Each language used 1,400 distinct passages and 596 unique question/option strings. Cache generation including native evaluation took 315.7 s EN and 341.2 s ES. The full passage channel averaged 33,413 bytes EN and 37,776 bytes ES (30,455 and 34,431 FP16 token vectors respectively), versus 1,536 for the mean. Excludes framing, questions and options. This is not a matched-bandwidth comparison. Each of 18 independent fits used 512 updates, 32,000 training decisions, no model selection. Terminal predictions and epoch losses, not trained weights, are the retained evidence.

Use the [pinned S2D mde inputs](COG-EXP-020S2D-inputs.json) in a local model directory and a fresh private output path. Scoring code was frozen at `85cf90a`. To check the [published predictions](COG-EXP-020S2E.json) without the reader or training, run just the final command with the project and CPU Torch available.

```sh
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=runs/ms6-s2/extraction-reproduction
mkdir -p "$out"
date -u +%s > "$out/start"
python -m scripts.ms6_s2e cache "$out" --model "$MDE_DIR"
python -m scripts.ms6_s2e fit "$out"
date -u +%s > "$out/end"
python -m scripts.verify_ms6_s2e --collect "$out" --receipt "$out/result.json"
python -m scripts.verify_ms6_s2e
```

Prediction strings follow generator order; 0/1 select candidates and 2 is abstention. Native predictions preserve best span and signed margin. The verifier checks panel hashes, recomputes counts, aggregates permutations and prints each gate. The repeated-response diagnostic compares adjacent decisions in offsets 0–5 of each ten-character family; quantities and dates are the last 32 families. Paired removals occupy offsets 6–9. Do not pool the ten permutations as independent studies.
