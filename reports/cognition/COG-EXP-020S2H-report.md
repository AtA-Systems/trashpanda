# MS6 S2H · Finding a fact is easier than telling who did what

Owner: [COG-EXP-020S2H](../../docs/research/record/COG-EXP-020S2H.md)

**Multilingual E5-small ranked the correct single sentence first on every question. Neither retrieval model reliably distinguished two passages that exchanged the people doing the actions.** Keep E5 as a sentence-ranking reference, not as a qualified reader. No model cleared the [frozen gate](../../docs/experiments/COG-EXP-020S2H-protocol.md).

## The distinction

Consider “How many bolts did A receive?” Single-fact ranking offers four separate sentences: A received bolts, A signed, B received bolts, B signed. The harder test offers two alternatives:

- A received 140 bolts. B signed on 2041-05-14.
- B received 140 bolts. A signed on 2041-05-14.

Only the first supports the question. Repeat with the signing sentence first in both alternatives. Ask about both people and both properties. A family requires **all eight strict wins**. This is ranking supplied evidence, not retrieving an answer value. We used 16 invented name pairs from [S2G](COG-EXP-020S2G-report.md) in English and Spanish; familiar and new refer to that study’s wording, not training exposures of the frozen retrievers.

## Results

Each row has 64 questions. Names are ranked among 32, single facts among four. The last two columns count wins on the two-passage contrast by sentence order. Ties fail. The first block uses the preregistered decision wording.

| Wording | Model | Language | Name /64 | Fact /64 | Bolts first /64 | Signing first /64 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| New | E5-small | EN | 64 | 64 | 32 | 32 |
| New | E5-small | ES | 64 | 64 | 32 | 31 |
| New | Multi-ColBERT | EN | 64 | 59 | 30 | 34 |
| New | Multi-ColBERT | ES | 64 | 64 | 29 | 56 |
| New | mDeBERTa mean | EN | 2 | 15 | 33 | 33 |
| New | mDeBERTa mean | ES | 3 | 18 | 33 | 31 |
| New | Word overlap | EN, ES each | 64 | 64 | 0 | 0 |
| Familiar | E5-small | EN | 64 | 64 | 32 | 32 |
| Familiar | E5-small | ES | 64 | 64 | 32 | 31 |
| Familiar | Multi-ColBERT | EN | 64 | 37 | 32 | 32 |
| Familiar | Multi-ColBERT | ES | 64 | 64 | 17 | 32 |
| Familiar | mDeBERTa mean | EN | 2 | 26 | 33 | 37 |
| Familiar | mDeBERTa mean | ES | 3 | 19 | 33 | 34 |
| Familiar | Word overlap | EN | 64 | 32 | 0 | 0 |
| Familiar | Word overlap | ES | 64 | 64 | 0 | 0 |

**No arm solved even one of 16 families across both sentence orders** in either language or wording. Multi-ColBERT solved 11/16 on new Spanish wording with signing first but 0/16 with bolts first. All other model/wording/language cells had zero complete families even within one order. The strongest total was 85/128, below the 96/128 cutoff. The order split makes the apparent Spanish advantage unreliable.

Word overlap tied on all 128 swaps, not 128 wrong strict preferences. Neural models had no exact swap ties. Name-only and predicate-only controls each scored 64/128 neural wins with zero complete families by construction. E5 and Multi-ColBERT both beat every same-property, wrong-name distractor. For the same-name, wrong-property distractor, their win counts equal their single-fact counts. On new wording mDeBERTa won 32/64 EN and 36/64 ES against wrong property, 34/64 EN and 32/64 ES against wrong name. This control is a raw content mean of a QA model, **not** native joint QA or the learned S2G projection.

Mean signed swap margins on new wording (EN, ES): E5 +0.0000143, +0.0000361; Multi-ColBERT +0.00362, +0.01025; mDeBERTa +0.0000810, −0.0000386. Familiar: E5 +0.0000192, +0.00000546; Multi-ColBERT +0.00280, −0.00465; mDeBERTa +0.00000322, −0.0000193. MaxSim sums and single-vector cosines have different scales. A small positive mean is not consistent binding.

## Interpretation and limits

The [E5 training objective](https://arxiv.org/abs/2402.05672) and [ColBERT late interaction](https://arxiv.org/abs/2004.12832) suit separate encoding. The name screen improved markedly relative to raw QA means, but exact word overlap also solved that screen and all new-wording individual facts. The swaps isolate a limitation of **these scoring rules and checkpoints**, not proof that the messages contain no relational information. No new training, token attribution or generalization to natural documents was tested.

After the failure we checked [NevIR](https://arxiv.org/abs/2305.07614), which also finds that neural ranking can struggle on lexically similar alternatives. It tests negation, not this assignment swap; it is context, not a replication. The next distinct question is whether a reader trained to locate answer spans with separate query and passage encoding can recover the right value. [DensePhrases](https://arxiv.org/abs/2012.12624) is relevant but **not evaluated**: its [multi checkpoint](https://huggingface.co/princeton-nlp/densephrases-multi) alone is 1,299,998,782 bytes, larger than available local disk even before these downloads. Its English QA training is not evidence of Spanish support. No retrieval index is needed for a future supplied-passage test. No further run follows automatically.

## Reproduction

24 December 2026, frozen at `1318876`. Local x86-64 CPU, two Torch threads, deterministic FP32 inference, 140.52 seconds against 1,800 allowed, no GPU, no restart or training. Python 3.12.3, Torch 2.15.0+cpu, Transformers 5.27.0, tokenizers 0.23.3 and SafeTensors 0.8.0. Load, encoding and scoring across both languages: E5 26.14 s, Multi-ColBERT 35.90 s, mDeBERTa 78.02 s. Not serving benchmarks.

Per language, 160 distinct document inputs including names, 162 query inputs including controls. Raw FP32 document / query bytes excluding framing: E5 245,760 / 248,832; mDeBERTa 491,520 / 497,664; Multi-ColBERT 949,760 / 2,654,208 EN and 1,195,520 / 2,654,208 ES. No matched-capacity claim.

Use [file pins](COG-EXP-020S2H-inputs.json) with local directories `$ROOT/e5`, `$ROOT/col` and `$MDE_DIR`. Follow the [E5 model card](https://huggingface.co/intfloat/multilingual-e5-small) and the [Multi-ColBERT serialized configuration](https://huggingface.co/VAGOsolutions/SauerkrautLM-Multi-ColBERT-33m/blob/013759e3bc6ec5688b58f84e98a59e5a2cde4171/config_sentence_transformers.json). The latter specifies a 32-position expanded query despite conflicting README prose. The local implementation uses the shipped BERT encoder and dense layer with PyLate-style MaxSim; it has not been parity-tested against PyLate. No model code downloaded or weights redistributed.

```sh
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.ms6_s2h --run "$ROOT" "$MDE_DIR" "$NEW_OUT"
# Check published matrices only, without accessing model files:
python -m scripts.ms6_s2h
```

[Score matrices](COG-EXP-020S2H.json) follow generator order. Columns: 32 names, four atomic facts, then two alternatives per order. Rows: first person quantity/date then second person quantity/date. Verifier outputs name, fact, same-name, same-property, total swap wins, families by order, both orders, ties and mean signed margin.
