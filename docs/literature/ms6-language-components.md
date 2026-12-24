# How small can a language component be?

**Trashpanda · MS6 literature review · 24 December 2026**

English and Spanish · pretrained components versus training from scratch

**Recommendation: test a pretrained reader before paying for a larger training run.** Models below one billion parameters can perform specific inference and reading tasks after fine-tuning. That is stronger evidence than a guess about size, but not proof of general understanding. There is no comparable evidence yet that Trashpanda's small core can use what those models know through a fixed, replaceable interface. That is the uncertainty worth testing first.

## The hypothesis and the evidence

The idea is that a system that only needs to read should be smaller than one that must also reason and write. A successful combined model establishes an upper bound for reading *on the tasks it passes*: the whole model can be reused. It does not prove a strictly smaller reader exists. The same weights can track entities, resolve references and generate text. Fortunately, we can test the premise against actual smaller models rather than assuming a division of labor.

### Task-tuned evidence

| Model and scale | Published result | What it establishes |
| --- | --- | --- |
| [XLM-R Base](https://arxiv.org/html/1911.02116v2#S5.T1), about 270M | After English task fine-tuning, XNLI accuracy 85.8% English and 80.7% Spanish, three labels. | A reader alone can transfer some sentence-pair inference across these languages. Not a frozen-feature result. |
| [ByT5-small and mT5-small](https://arxiv.org/pdf/2105.13626v3#page=7), about 300M each | On XQuAD with translated training examples, 74.0 vs 71.3 F1 and 59.9 vs 55.7 exact match, respectively. | Byte-level passage answering is possible below 1B. These are multilingual aggregates for whole fine-tuned systems, not Spanish-only or detached decoder results. |

### Base models: context, not a leaderboard

| Model and scale | Published result | What it establishes |
| --- | --- | --- |
| [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/blob/a10cc1512eabd3dde888204e902eca88bddb4951/README.md), base | English zero-shot: 54.5 HellaSwag but 52.5 WinoGrande, just above a 50% binary baseline on the latter. | Plausible continuations do not guarantee reliable reference resolution. |
| [Qwen2.5-0.5B and Qwen3-0.6B](https://arxiv.org/html/2505.09388v1#S3.T8), base | On multilingual math word problems (MGSM), 12.07% and 30.99%; Gemma 3 1B base scored 1.74% under the same evaluation. | A smaller model can beat a larger one on a reasoning task. Training differs; math is not a reading test. |
| [Gemma 3 1B](https://ai.google.dev/gemma/docs/core/model_card_3), pretrained | English WinoGrande 58.2, five-shot; PIQA 73.8, zero-shot. | A useful generation-capable reference, not a universal threshold or a matched comparison to ByT5. |
| [Llama 3.2 1B](https://github.com/meta-llama/llama-models/blob/4a9ff6aede5cb4e036542132bb4f8b77a3134908/models/llama3_2/MODEL_CARD.md), base | English: 49.2% one-shot SQuAD exact match; 28.0 three-shot DROP F1. Meta lists **1.23B** parameters and teacher distillation. | A near-billion comparator, not evidence under a strict billion-parameter cap. |

**Best evidence for the hypothesis:** XLM-R for a separate reader; ByT5 for a byte-level system. Neither establishes a minimum size, robust abstention, or independent component replacement. Compare scores only within matched evaluations. Model names are rounded; check distinct stored weights before enforcing a budget.

## What the 10M experiment can tell us

[The continuation stopped early](../../reports/cognition/COG-EXP-020S2C-report.md#early-stop). Each component had 10.72M parameters and saw roughly 14–15 passes through one language stream. Five of six readers still had their best validation loss at the last save. All six writers were past their best. None met the original convergence rule.

- **Reader:** the selected English snapshot solved 32 of 108 complete constructed families, versus 33 untrained and 19 after the first pass. Negation supplied 30 of those 32. This readout did not isolate a learned advantage; it did not prove that semantic information was absent.
- **Writers:** the selected English and Spanish snapshots preferred the correct ending in 14/32 and 15/32 choices. A fixed word preference gets 16/32. Neither followed all four assignments in any of eight scenarios. The examples were related, not 32 independent trials. This cannot establish a capacity ceiling.

### Bytes are not words or parameters

The [original tiers](../experiments/COG-EXP-020S2-protocol.md) were convenient exposure contrasts, not known acquisition thresholds. Counts below are per language. The [10M word-run counts](../../reports/cognition/COG-EXP-020S2-report.md) are measured; larger rows extrapolate at the same density, not measured linguistic tokens. Repetition increases exposure, not the amount of new text.

| Stream | Training bytes | Approximate EN / ES word runs | Interpretation |
| --- | ---: | ---: | --- |
| 10M | 9,994,240 | 1.67M / 1.60M | Completed small-data pilot |
| 100M | 99,942,400 | 16.7M / 16.0M | Prepared, on hold; plausible lower-scale contrast |
| 1B | 999,424,000 | 167M / 160M | Hypothetical larger contrast, not a minimum |

[Zhang et al.](https://arxiv.org/pdf/2011.04946v1#page=2) studied English RoBERTa variants pretrained on **words**. Many probed linguistic features became accessible with 10M–100M words; broader downstream performance continued to benefit from more. At our density, that band corresponds roughly to **60–630 MB per language**. It places 100M bytes near the low end, not at the top. [BabyLM](https://arxiv.org/pdf/2301.11796v1#page=2) chose similar word budgets for a challenge, not as success thresholds. Neither study calibrates our Spanish corpus, byte objectives or architecture.

[Data-constrained scaling](https://arxiv.org/pdf/2305.16264v5#page=1) found similar loss for up to about four passes versus fresh data in its setting, then diminishing returns. That is not a four-pass law for semantics. [Chinchilla](https://arxiv.org/abs/2203.15556v1) optimizes loss under compute constraints; converting a token ratio into a byte requirement for a masked reader is not justified. [TinyStories](https://arxiv.org/pdf/2305.07759v2#page=1) demonstrates coherent simple English below 10M parameters on restricted synthetic stories. It is a counterexample to a universal size floor, not evidence of bilingual grounding on web prose.

## What to reuse and what to train

**Start with a frozen reader, not a new language model.** Use XLM-R Base as an English/Spanish reference. Keep token-level states and offsets. Compare a small trained readout with an ordinary task-tuned reference on the same examples. A good fine-tuned result and a poor frozen readout are different findings: the task may be learnable without being accessible through the selected representation.

| Option | What to connect | Main risk |
| --- | --- | --- |
| Shared multilingual reference | One XLM-R reader; deterministic span output first. | Shared pretraining may supply alignment. This tests feasibility, not independent language partners. |
| Byte-level reference | Intact [ByT5-small](https://huggingface.co/google/byt5-small/blob/68377bdc18a2ffec8a0533fef03b1c513a4dd49d/config.json), then replace its encoder memory with projected messages. | The 12-layer encoder and four-layer decoder learned together. The decoder expects a sequence of hidden states, not an arbitrary vector. |
| Different model families | XLM-R reader plus [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) writer. Only the answer record reaches the writer. | A fluent writer can invent facts. A text record is a baseline, not proof that a latent interface works. |
| Independent language partners | Separately pretrained English and Spanish encoders, such as [English BERT base](https://huggingface.co/google-bert/bert-base-uncased/blob/86b5e0934494bd15c9632b12f734a8a67f723594/README.md) (110M) and [Spanish BETO](https://huggingface.co/dccuchile/bert-base-spanish-wwm-cased/blob/c4d86612f51b4f46759c8390d1798c2febe71b93/README.md) (similar scale, cased XNLI 82.01 in its own evaluation), each with its own adapter to one fixed specification. Replace writers independently too. | Tokenization and pretraining differences confound transfer. Verify lineage, overlap, language support and licenses before selection. |

**Adapter first, LoRA second.** Train a small projection or a fixed number of learned queries over frozen states. Keep a separately budgeted source-span pointer for unfamiliar values. As one testable target, predict links between event and argument spans, polarity and reference links with source offsets. Use independent annotations, not answer labels or a domain-specific fact list. Compare against an equal-byte continuous message; the explicit target may omit meaning. Freeze them before core training. [BLIP-2](https://arxiv.org/abs/2301.12597v3) is a precedent for connecting frozen components in another modality; [MAD-X](multilingual-representations.md#mad-x) separates language and task adapters. Neither guarantees alignment here.

If the external adapter fails but direct task adaptation succeeds, compare [LoRA](https://arxiv.org/abs/2106.09685v2) in selected attention projections as a separate intervention. For example, rank 8 on query and value in twelve 768-wide layers adds **294,912** weights: 12 × 2 × 8 × (768 + 768). It does not remove the backbone. Freeze the adapted partner before introducing the core; report any partner-specific retraining as adaptation, not a drop-in swap.

**Budget the system, not just the adapter.** The [XLM-R checkpoint](https://huggingface.co/FacebookAI/xlm-roberta-base/blob/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089/config.json) has about 279M weights (the paper rounds its base architecture to 270M); the word table alone accounts for 250,002 × 768, about 192M. A shared 279M reader plus 494M writer is about 773M weights before the bridge and core, roughly 1.55 GB in 16-bit storage alone. Duplicating both for two languages would exceed 1B stored parameters. Report distinct stored, active per answer and trainable counts separately, plus message bytes including pointers, peak memory, latency and training cost. A smaller direct QA model is a necessary comparator.

## The smallest useful next test

**Decision to make:** is the bottleneck language acquisition, the measurement, or communication with the core? Start with the first test only. These are proposed comparisons, not approved runs or changes to the frozen protocols.

1. **Calibrate the test before training a bridge.** Use the original diagnostic as a continuity check. Separately prepare adjudicated EN/ES examples from held-out documents. Include unfamiliar names and numbers, role reversals, negation, cross-sentence references, paraphrases and plausible distractors. Split by document and entity. Run a competent task-tuned reference as a positive control, plus spelling, position, shuffled labels and an untrained encoder. Use newly authored counterfactuals: holding out web pages locally cannot rule out pretrained exposure. Advance only if the reference beats controls on complete families in both languages and reacts correctly to evidence removal. Otherwise inspect labels, task fit and readout first.
2. **Localize information loss.** Measure direct reading, then reading through the bounded message. Supply correct facts to the core and correct answer records to the writer as separate controls. Keep question and passage encoding separate so the reader cannot silently perform the entire QA task. A pointer may resolve only a selected value, not reopen the passage for the writer. If the direct reader succeeds but the message fails, change the interface, not the corpus.
3. **Test whether the core contributes.** Compare against a shallow no-core readout, a text handoff and direct QA. Shuffle messages and remove evidence; check that unsupported answers disappear. Train the core separately, freeze it, then swap one partner at a time without tuning. Compare English-only core training with Spanish transfer. Success with one shared multilingual model is not evidence of independent replacement.

**Example.** “Nora sent 37 bolts to Ivo. Mina sent 82 to Sol.” Ask how many Ivo received. Swap the recipients: the answer must change from 37 to 82. Paraphrase: it must stay fixed. Remove the supporting sentence while retaining both numbers in distractors: the system must abstain. A model that copies the first number will fail even when every number is spelled correctly.

Score evidence selection, exact normalized short answers, false answers on unsupported cases and complete contrast families separately on EN→EN, EN→ES, ES→EN and ES→ES. Report uncertainty by document/entity family and require improvements over controls on each route, not just a pooled mean. Set thresholds before scoring. Extended prose is exploratory, not an [MS7 prerequisite](../research/milestones/ms06.md#decision).

**When would 100M be worth it?** If the positive control works and the question remains whether unique text helps the existing architecture, compare fresh and repeated data from the same step-610 parents at equal updates under the same schedule. The adaptive continuation is not that control. If a frozen reader already preserves the needed distinctions, prioritize interchange instead. A jump to 1B bytes needs a separate rationale and budget.

### Review scope

Targeted review, not a systematic survey or replication. Source locations: XLM-R v2 Table 1; ByT5 v3 Tables 1 and 4; Qwen3 v1 Table 8; SmolLM2 base evaluation table; Gemma 3 online model card, PT language table; Llama 3.2 base reading-comprehension table. See the [literature register](README.md) for review depth and sources. Antigravity contributed an independent critique of the parameter argument and proposed the data-scale and no-core checks. Numerical claims were checked against the cited sources. No training or allocation is authorized by this review.
