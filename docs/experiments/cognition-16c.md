# 16C · Independent decoder scaling

**Implementation protocol, not a compute authorization.** [MS3 roadmap](../roadmap/modular-cognition.md) · [16B](cognition-16b.md)

## Decision to inform

What is the smallest decoder that reliably turns a frozen core's answer into a short, correct sentence in the requested language? Does a larger decoder help it use a familiar answer in a different sentence? Keep meaning, form, and cost separate. A small decoder matching a bigger one is a useful outcome.

The MS2 anchor supplies 32 × 256 answer slots for an identifier, not the passage, question, route history or entity description. In this task, `e0`–`e7` are destinations and `v0`–`v7` are values. A decoder may say where you arrive or give the requested value. Do not require it to name a box, explain a path or supply evidence that was never encoded. Do not introduce aliases, new reasoning operations, memory, or a question side channel. This is a short, controlled generation study, not a free-form fluency benchmark.

## Matrix and controls

- Original MS2 systems 13100, 13101, 13102. Freeze both installed encoders, the installed 256-wide separate-bank core (eight steps), anchor and other decoder. Check frozen weights before and after. Do not select 16A or 16B replacements here; joint composition belongs to 16D.
- Four internal widths **64, 128, 256, 512** × two output languages (EN, ES) × three parents = **24 independent fits**. One decoder per fit, not one per phrasing. All widths keep the learned input adapter, four heads, one pre-norm transformer decoder block, feed-forward width 4× internal width, no dropout, and the same eight-output-token limit including EOS. Use `TextDecoder`'s ordinary path at 256, replacement path otherwise. No change to the public answer interface.
- Fresh 256 under the identical decoder recipe is the size control. The installed MS2 decoder is a deployment reference only for its native canonical style, with its original vocabulary. It was not trained on the new phrasing task. Do not treat a change from the installed decoder as a pure width effect.

## One meaning, three ways to say it

Use a decoder-local start token to select a style. The ordinary BOS is N, so the default decoder remains callable with answer slots alone. For diagnostic calls, substitute a local C or R start token for BOS, never append anything to the answer slots. The token identifies only the style, never the language, answer type, task, symbol or gold text. Select the output language by installing a decoder. No supplied sentence prefix or teacher forcing at evaluation.

| Style | English destination | Spanish destination | English value | Spanish value |
|---|---|---|---|---|
| C · MS2 canonical | The destination is e3. | El destino es e3. | The value is v5. | El valor es v5. |
| N · natural default | You arrive at e3. | Llegas a e3. | The value you want is v5. | El valor que buscas es v5. |
| R · alternative | Your final destination is e3. | Tu destino final es e3. | The answer is v5. | La respuesta es v5. |

Use one training-only vocabulary per output language shared across fresh widths. Keep each identifier a single token, separate the final period, and join it without a space for display and comparison. Suppress PAD, BOS and style-start tokens in generated text. Do not restrict decoding to valid answer sentences. Use the same greedy decoder in all three modes. Validate all target lengths, vocabulary coverage, punctuation and termination before fitting. The examples specify the proposed strings; review both languages before freezing.

**Why include R?** The 16 symbols are so few that learning a fixed sentence for each would be easy to mistake for flexible expression. Train C and N on all 16. Train R on only `e0 e2 e4 e6 v1 v3 v5 v7`; reserve the complementary eight R combinations for the final readout. The same split applies to both languages and all parents. Thus every word, identifier and sentence frame is trained, but not every identifier–frame combination. This probes recombination, not novel vocabulary or unseen syntax. Compare R with N on the **same** held-out symbols and report seen R separately. Never use held-out R combinations for stopping or tuning.

## Training schedule

1. Generate targets from the original frozen anchor's `answers` for each permitted symbol. Use only the anchor and fresh decoder in training, not core predictions, encoder text, decoder distillation or gradients through partners. Optimize teacher-forced, per-example non-padding token cross-entropy including EOS. Score generated sequences separately.
2. Use the MS2 decoder budget: **1,000 updates**, batch 16, FP32 AdamW, learning rate 0.0003, weight decay 0.01, gradient clipping at 1. Shuffle two copies of the 40 permitted examples per five-update block using seed `160242 + block_index` (zero based). Present the identical order across widths, languages and parents. This is 16,000 presentations per fit, **not** 16,000 distinct training examples. Seed each fit `1620000 + 100*parent_index + 10*language_index + width_index`, zero based in the order above.
3. Record training loss and pre-clip gradient norm in 50-step windows. Every 100 steps measure greedy reconstruction on the 40 training combinations and C/N paired validation accuracy on the same fresh validation panel, pooling English and Spanish inputs for each decoder fit. Keep all unseen R combinations outside these checks. Report all fits at the same final step. No automatic extension, seed selection or best-checkpoint search. If the study must close early, record the common boundary and missing comparisons.
4. Equal exposure is primary. Also capture the last whole update within each language's width-64 full-run counted forward/backward budget using actual padded shapes. Capture weights at the exact step even if it precedes the first durable save. Report training work, parameters, convergence speed, memory, elapsed time and checkpoint overhead. Early snapshots measure budget efficiency, not capacity ceilings.
5. Prepare and validate on CPU first. If compute is authorized, pilot the complete cohort, verify checkpoint replay and measure cost before training. Retain two resumable boundaries; save at 250, 500, 750 and 1,000. Review validation before one separately approved final evaluation. No GPU or clock is reserved by this draft.

## Evaluation: distinguish decoder errors from upstream errors

**Direct anchor check:** Greedily decode the clean answer representation of every symbol. Report exact identifier, intended sentence, and termination counts by language and style. Keep R seen and held-out counts separate (eight each). Counts are more informative than percentages for such a small inventory.

**Integrated check:** Use new deterministic paired worlds with the four 16B tasks (one hop, early and late two hops, variable lookup). Draw with seed 160242, 32 validation and 128 test pairs per task, disjoint canonical facts from each other and earlier 16A/16B scoring panels. Use familiar MS2 Template 0 **inputs only** to avoid changing reading difficulty with output style. Verify paired questions have distinct answers. No historical scored exports. Feed structured, English and Spanish inputs through the same frozen core once each and reuse those exact answer slots across decoder widths, styles and output languages. Keep the two structured routes separate from the four language routes.

- **Primary:** paired correctness on N, both questions in the pair producing the intended identifier in a well-formed target-language sentence. Average equally over tasks, four language directions and parent systems. Report each block and paired gains/losses vs fresh 256. Report C separately against both fresh 256 and installed C.
- **Decompose errors:** report identifier correctness regardless of form, exact requested form regardless of identifier correctness, their joint success, exhaustion, missing/multiple symbols and unexpected extra material. The exact wording score measures adherence to a controlled form, not intrinsic fluency. Include a small fixed, non-selected sample for human review.
- **Decoder isolation:** for each source and parent, record the frozen anchor classifier's read of the core answer. Report decoder agreement with that read and performance where the read was correct, with denominators. This is a diagnostic, not an oracle. A decoder can faithfully verbalize a wrong core answer.
- **R diagnostic:** compare individual outputs rather than requiring both queries to fall in the same symbol partition. Group by the intended answer, not the prediction. Show seen vs held-out R and paired R − N on each subset, separately for destinations and values. Do not count repeated occurrences as new symbol types or routes as independent samples.

**Decision for 16D:** identify compact candidates on the accuracy/cost trade-off and retain fresh 256 as a reference. If all widths saturate, report what the smallest tested decoder achieved and where it learned fastest. If all fail on unseen combinations, record that limit without expanding the task or delaying composition. Linguistic diversity and richer answer representations remain separate research questions.


## Reproduction and measured workload

```sh
PYTHONPATH=src uv run --no-sync python scripts/s16c_prepare.py prepared/s16c/stream.pt
OMP_NUM_THREADS=1 PYTHONPATH=src:. uv run --no-sync python -m pytest -q tests/test_s16c*.py
```

Preparation freezes both language streams, tokenizers, construction source and world hashes. The artifact has no score or checkpoint data. The same 35-token vocabulary size and padded shapes apply to both languages. Counted FLOPs use PyTorch math attention on CPU, one teacher-forced forward/backward batch, excluding anchor generation, optimizer, validation and transfers.

| Internal width | Parameters per decoder | FLOPs per update | Matched update |
|---|---:|---:|---:|
| 64 | 88,227 | 108,412,928 | 1,000 |
| 128 | 307,491 | 355,237,888 | 305 |
| 256 | 1,139,235 | 1,264,123,904 | 85 |
| 512 | 4,375,587 | 4,742,840,320 | 22 |

One proposed T4 cohort, 35,463,240 trainable parameters and 38,823,690,240,000 counted FLOPs in total. Use the [16B worker contract](cognition-16b.md#implementation-and-preflight) with `scripts/run_s16c.py`, study `s16c`, the new prepared stream and a separate absolute deadline at most one hour from launch. A resumed generation keeps the original deadline. Save work-matched weights inside the rolling checkpoints; 64 uses its final state. Replay the disposable update before study training. Validation caches frozen upstream outputs and never backpropagates through them. The caller must supply verified parent and checkpoint payloads to `s16c_eval.evaluate(parents, load, 'val', device)`; use `'test'` only after explicit final approval. Do not interpret the common learning rate as optimal for each width.

## Close decision · 2026-12-19 Chicago time, before held-out scoring

All 24 training runs closed at step 1,000 (generation 5). Following validation review the investigator approved one CPU evaluation of the frozen panel, including the withheld R combinations and precomputed matched-work weights. Verify the width-64 matched and terminal tensors are identical, then reuse that prediction set with the appropriate reference for each comparison. No selection by score, further training, or new allocation. Keep samples and per-query flags private.
