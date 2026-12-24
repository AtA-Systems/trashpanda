# MS6 S2J · The verifier rejected correct answers and missed role changes

Owner: [COG-EXP-020S2J](../../docs/research/record/COG-EXP-020S2J.md)

**Do not advance this verifier.** On the primary English test, a small independently trained passage-aware verifier delivered only 15.3% of supported answers and rejected 86.1% of unsupported ones. Its balanced accuracy was 50.7%, below a threshold on the frozen reader's score alone (54.9%). Two of three fits rejected everything on this test. The third was accurate on familiar sentence structures but fell to 52.1% when the roles were harder to distinguish.

## What was tested

[S2I](COG-EXP-020S2I-report.md) recovered competing values from an already relevant passage but often chose the wrong document when both contained the same value. Here a verifier had to **accept or reject a single proposed span** without access to the other passage, a paired question, gold locations or text. Three frozen DensePhrases encoders supplied two question vectors, contextual passage states and a proposed span. The new readout alone was trained. [Protocol and decision rules](../../docs/experiments/COG-EXP-020S2J-protocol.md) · [Literature and multilingual alternatives](../../docs/research/record/COG-J-098.md).

Example of the primary structure, with shortened names:

> To Ana, Ben handed 397 screws. On 2058-01-22, Ben registered while Ana waited.

“How many screws was Ana given?” should release 397. The same question about Ben should not: the passage gives no quantity that Ben received. Both names occur twice and the giver is closer to the quantity. Each family exchanges names, reverses sentence order and asks both properties of both people. All 16 decisions must be correct. The generator uses invented names, not these illustrative ones.

## Results

Balanced accuracy counts exact answers accepted for supported questions and rejections for unsupported ones. All rows below have equal class sizes. Each learned column averages three fits on the **same** examples. The first three test conditions reuse the same 24 pairs, not 72 independent families.

| Condition | Score only | Span endpoints | Passage-aware | Span masked |
| --- | ---: | ---: | ---: | ---: |
| Fit, 96 families | 52.9% | 78.7% | 64.4% | 83.9% |
| Held-out names and values | 53.4% | 61.6% | 63.5% | 81.2% |
| Same passages, new questions | 52.6% | 61.5% | 63.6% | 81.2% |
| **New role structure and new questions** | **54.9%** | **54.6%** | **50.7%** | **56.3%** |
| Earlier S2I evidence pairs, now judged singly | 50.0% | 49.5% | 49.1% | 50.3% |

| Primary test | Supported delivered | Unsupported rejected | Complete families | S2I supported values delivered |
| --- | ---: | ---: | ---: | ---: |
| Score only | 36/192 | 175/192 | 0/24 | 96/192 |
| Span endpoints | 320/576 | 309/576 | 0/72 | 222/576 |
| Passage-aware | 88/576 | 496/576 | 0/72 | 109/576 |
| Span masked | 346/576 | 303/576 | 0/72 | 239/576 |

The primary passage-aware arm missed the 75% delivery, 50% complete-family and ten-point improvement requirements. It cleared 75% rejection, but blanket rejection alone would clear that. It preserved only **18.9%** on the previous two-value panel, versus 90% required. Before verification, frozen extraction recovered 191/192 answers there and all 192 supported answers on the primary panel. Errors here cannot be explained by failing to locate the supported primary span.

## Why the averages need care

| Passage-aware seed | Fit | Held-out names | New questions | New roles | S2I values delivered |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 49.9% | 50.0% | 50.0% | 50.0% | 0/192 |
| 23 | 50.1% | 50.0% | 50.0% | 50.0% | 50/192 |
| 47 | 93.2% | 90.4% | 90.9% | 52.1% | 59/192 |

Seeds 11 and 23 accepted just 27 and 1 of 1,536 fit decisions, respectively. Their final binary losses were 0.694 and 0.693, versus 0.341 for seed 47. Initialization and example order vary together. This is consistent with unstable training but does not identify its cause. Even the strongest fit failed the role shift. The shift changes several features together: argument order, proximity, name frequency, date placement and an extra clause. It does not isolate which broke generalization.

The masked verifier reached 95.8%, 51.6% and 96.4% with changed questions, then 64.6%, 50.0% and 54.4% with new roles. It excludes selected tokens and zeroes the endpoint projections, but remaining states are contextual and the mask depends on the extractor. High scores are compatible with positional or template shortcuts. They do not prove the answer is irrelevant. Span-only primary results were 54.7%, 53.9% and 55.2%. No seed of any arm solved a complete primary family or a complete earlier evidence family.

## Interpretation and next decision

Antigravity reviewed the design and outcomes. The [HANS shortcut analysis](https://arxiv.org/abs/1902.01007) motivates keeping assignment reversals in every evaluation. [Seed sensitivity in pretrained model fine-tuning](https://arxiv.org/abs/2002.06305) is relevant caution, not direct evidence about these frozen-reader probes. We cannot conclude that role information is absent from the states, or that a larger core is necessary. A verifier can decline a wrong proposal; it cannot retrieve a better one.

Before adding another verifier, isolate whether the frozen messages can distinguish giver from recipient while controlling sentence form. Compare against a model trained specifically for entailment as an external reference, not a replacement that silently reads the source inside the core. No such trial was run. [XPR](https://aclanthology.org/2022.acl-long.288/) includes English–Spanish phrase pairs but does not establish independently encoded Spanish QA. The confirmed [Icelandic–English precedent](https://aclanthology.org/2022.mia-1.4/) does not close that gap.

## Reproduction

24 December 2026. Freeze `3a52ae3`. Linux x86-64, two CPU threads, Python 3.12.3, Torch 2.15.0+cpu, Transformers 5.27.0, tokenizers 0.23.3. Wall time 426.67 s including 130.93 s for encoding and cache creation; 1,800 s budget. Peak RSS 1,546,932 KiB. One run, no restart, no GPU. Encoded 736 documents and 640 questions once each. S2I extraction strings reproduced exactly for all 448 prior decisions. The 57,195,963-byte private feature cache is not required to verify published results.

The span verifier has 154,561 parameters; context and masked instantiate 235,297 each (the masked endpoint projection is unused). Nine fits, 480 updates each. Terminal weights only for inference; retained evidence is predictions, logits, training losses and metrics, not a deployable checkpoint. Score-only cutoff 138.09005737304688 fitted on training decisions. [Cold-start pins](COG-EXP-020S2I-inputs.json) · [Receipt](COG-EXP-020S2J.json).

```sh
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Private S2I input directory, new private output directory:
python -m scripts.ms6_s2j --run "$INPUTS" "$NEW_OUT"
# Published receipt only; no model loading or inference:
python -m scripts.ms6_s2j
```

Each count vector reports total, unsupported, correct extracted before verification, correct delivered, unsupported rejected, wrong accepted and complete families. The values panel has six decisions per family and no unsupported questions; report delivery, not balanced accuracy. All 60 count vectors were also cross-checked by independent array reductions. No real-world, multilingual or interchangeable component qualification follows.
