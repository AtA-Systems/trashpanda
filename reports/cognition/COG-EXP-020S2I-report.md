# MS6 S2I · DensePhrases extracted values but often chose the wrong evidence

Owner: [COG-EXP-020S2I](../../docs/research/record/COG-EXP-020S2I.md)

**Keep DensePhrases as an English single-passage reference. Do not use its raw scores as evidence verification.** It met the [single-passage gate](../../docs/experiments/COG-EXP-020S2I-protocol.md) with 191/192 exact answers on the primary wording, but missed the separate two-passage gate.

## One supplied passage, two values of the same kind

The frozen phrase encoder processed every passage before the questions. Two frozen query encoders independently produced start and end vectors for each question. A pair of dot products selected the highest-scoring legal span. No value menu, location marks, reader updates or joint passage-question encoding. Character offsets render the selected text, so this is not generation from vectors alone.

| English wording | Property | Exact answers /96 | Complete families /16 | Same response twice /48 |
| --- | --- | ---: | ---: | ---: |
| Changed (primary) | Quantity | 96 | 16 | 0 |
| Changed (primary) | ISO date | 95 | 15 | 1 |
| Familiar | Quantity | 95 | 15 | 1 |
| Familiar | ISO date | 96 | 16 | 0 |

A complete family answers both names correctly on original, assignment swap and paraphrase. Both tasks cleared 12/16 on primary wording. Both errors involved Yorumi and Yorori on paraphrases. For example, asked when Yorumi signed, the model chose Yorori’s 2039-02-08 rather than 2039-01-01. This does not establish that name similarity caused the errors.

The [S2E joint mDeBERTa head](COG-EXP-020S2E-report.md) got all 32 supported primary value families right. DensePhrases reached 31/32 with separately encoded inputs. This is a different model and training objective, not a controlled architectural comparison. The two wording variants share passages, names and answer labels. Familiar and changed refer to the earlier diagnostic templates, not known training exposures of either pretrained system.

## Two candidate passages, same words and value

For “What was the number of bolts given to Calavi?” the two alternatives were:

- Calavi received 140 bolts. Caluno signed on 2041-05-14.
- Caluno received 140 bolts. Calavi signed on 2041-05-14.

The answer text **140** appears in both. Only the first supports the question. In this example the scores were 133.76 versus 131.77, correctly favoring the first. Across the panel, an exact answer string alone gave no assurance of support.

| Wording | Correct evidence /128 | Bolts first /64 | Signing first /64 | Correct in both orders /64 | All eight /16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Changed | 72 | 33 | 39 | 11 | 0 |
| Familiar | 75 | 32 | 43 | 12 | 0 |

The model returned the intended string on all 128 supporting **and** all 128 unsupported documents per wording. No score ties. Choosing the higher best-span score therefore gave only 56.25% primary evidence accuracy, below 96/128, with zero families reaching the required joint consistency (target 8/16). These contrast passages each contain only one value of the requested type. A type-matching shortcut suffices for the string but not the relation. Unlike the first test, the scorer must also compare scores across passages. This experiment did not test abstention.

**Post-score diagnostic:** Following Antigravity review, sum the two support-minus-distractor margins for opposite names, holding property, family and sentence order fixed. This cancels a query-independent additive preference for one passage. Only 36/64 primary and 37/64 familiar sums were positive (primary: quantities 20/32, dates 16/32). A fixed offset alone does not explain all the errors. This uses two questions together, not an improved single-question decision rule. These structured comparisons are dependent.

## Scope and next question

This is evidence for extracting a nearby value from an already relevant supplied English passage, not general relational reasoning. The three encoders were trained as a matched system. Reusing its passage states is not evidence of interchangeable partners, a learned independent core, Spanish transfer or robustness on unseen real prose. “Multi” refers to multiple datasets. The source [DensePhrases paper](https://arxiv.org/abs/2012.12624) distinguishes phrase learning from query-side retrieval tuning; we evaluated the base multi checkpoint, not a tuned search index. A narrow next question is whether the system can reject a plausible value assigned only to the wrong person. No extension was run.

## Reproduction

24 December 2026, code frozen at `be324cb`. One offline run on an x86-64 CPU, two Torch threads, seed 11 for initialization before strict weight loading. No training, GPU, interruption or recovery. 32.14 seconds inside the runner of 1,800 permitted, excluding download; peak process RSS 1,485,740 KiB. Python 3.12.3, Torch 2.15.0+cpu, Transformers 5.27.0, tokenizers 0.23.3. [Pins](COG-EXP-020S2I-inputs.json) include the checkpoint, config and cased SpanBERT vocabulary. Verified hashes before restricted weights-only memory-mapped loading; no remote model code. Checkpoint tensors total 324,932,354 parameters including unused poolers and filter. Three BERTs loaded sequentially. 160 distinct passages with 3,739 content tokens, one FP32 vector of width 768 per token, and 128 distinct questions each represented by two such vectors. These payload counts exclude offsets, source text and framing.

Local implementation follows [upstream encoder scoring](https://github.com/princeton-nlp/DensePhrases/blob/main/densephrases/encoder.py) and [question processing](https://github.com/princeton-nlp/DensePhrases/blob/main/densephrases/utils/squad_utils.py): untitled context, remove final question mark, cased vocabulary and exact dot products. No filter pruning or Wikipedia index. Exhaustive legal spans up to ten tokens; not a parity claim with the upstream full retrieval stack. Place the three pinned files together under a private directory. Run only the last command to verify the published [span and score receipt](COG-EXP-020S2I.json) without the model.

```sh
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.ms6_s2i --run "$INPUTS" "$NEW_JSON"
python -m scripts.ms6_s2i
```

Receipt order per wording: 96 quantity, 96 date, 128 evidence rows. Each evidence row stores the supporting then opposing result for audit; scoring never sees that label. In each eight-row family compare rows 0–3 to 4–7 respectively to reproduce the post-score margin sums.
