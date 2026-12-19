# 16B · Independent bilingual encoder scaling

**Design draft, not a run authorization.** MS3 asks whether changing one component buys useful capability at reasonable cost. This study is not a general reading benchmark, a search for a winning seed, or a requirement to solve every reasoning task.

## Question and controls

Can a smaller or larger encoder deliver the same meaning to an unchanged MS2 system when the wording changes? Separate three effects: refitting, encoder size, and the penalty for unfamiliar phrasing.

- Use the three original separate-bank MS2 systems (13100–13102), **not** the 16A refits. Freeze their structured anchors, installed 256-wide reasoning cores (eight steps, no memory), both decoders and the other encoder. Verify partner identities before and after. Train each replacement independently; an English question traverses only the English encoder and vice versa. Score both output languages from the same core answer.
- Four fresh internal widths **64, 128, 256, 512** × two input languages × three parents = **24 fits**. Use `TextEncoder`, one pre-norm block, four heads, feed-forward width 4× internal width, no dropout, learned query pooling, adapter and validity head. Fixed output: 32 × 256 plus mask. The ordinary 256 path must also apply its learned 256 → 256 adapter, not an identity bypass. Count actual parameters including embeddings. Do not change vocabulary or token budget between widths within a language.
- The **fresh 256** is the size control on every wording. Score the **installed encoder** on its native controlled wording only, with its original tokenizer. It has a different training history and vocabulary; do not interpret an unknown-word failure as evidence of limited capacity. Run structured inputs through the same core and decoders once per parent. This reference diagnoses downstream errors, not a mathematical upper bound.

## Same meaning, three readings

Use new synthetic worlds with the four 16A operations: one hop, two hops with either the first or second choice changed, and three distinct key assignments with lookup. Keep identifiers such as `e3` and `v5` in every condition. The frozen decoders emit these symbols; introducing names or colors would also test a new vocabulary-to-symbol mapping. Each world has two questions with different answers. Retain both questions, fact order and underlying structured targets across renderings and languages. No new skills, free-form generation, missing-information cases or distractor regimes in this comparison.

| Condition | Training | Evaluation on identical new worlds |
|---|---|---|
| C · controlled | Original Template 0 | Is familiar functionality retained? |
| N · natural, familiar construction | Three short prose families per task/language | Can it read new facts in a learned construction? |
| P · natural, unseen construction | None | Can it handle a different sentence or question structure using known words? |

Illustration for one of the two queries, not a frozen template bank:

- C: `variables find e3 after set e1 v2 ; set e3 v5 ; set e6 v2`
- N: “Box e1 contains v2. Box e3 contains v5. Box e6 contains v2. What is in box e3?”
- P: “Box e1 contains v2. Box e3 contains v5. Box e6 contains v2. What does box e3 contain?”
- Spanish P: “La caja e1 contiene v2. La caja e3 contiene v5. La caja e6 contiene v2. ¿Qué contiene la caja e3?”

Use simple route descriptions for graph tasks. Keep direction, starting point, edge labels and traversal order unambiguous. Represent self-loops explicitly. Balance training across C and the three N families equally. On validation and test, render each world once per condition per language. Assign N families within task independently of answers, with counts differing by at most one. For P, use two held-out families per split: one changes question syntax only relative to N, one also changes how facts are expressed. Balance both within task. Validation P and final P families must be distinct. Author and freeze both languages before fitting; check semantic equivalence and show examples for review. This tests bounded rephrasing, not arbitrary unseen vocabulary.

Use the existing whitespace tokenizer with consistent punctuation separation and case normalization for fresh encoders. Build one vocabulary per language from training material only. Cover the exact word forms in P across the three N families (e.g. `does` and `contain`, not just `contains`; check Spanish inflections separately). Verify coverage against the actual tokenized training stream before fitting, not just a vocabulary list. Verify that **every** evaluation token occurs in training, that complete held-out constructions are absent from training after replacing identifiers with placeholders, and that no input exceeds 96 tokens including BOS/EOS. Report length distributions; no silent truncation. Do not change installed tokenization. Validate deterministic render-to-fields round trips, including query changes, against the structured generator, not model predictions.

## Data and exposure

Proposed data seed **160142**. Use the `s16_data` paired draw logic with a new stream, not the 16A scored panels. Use the same fact distribution across splits, including the same distribution of two-hop label combinations; do not superimpose a held-out reasoning rule on the wording contrast. Split on canonical facts ignoring question, language, wording and row order; reserve validation and test before training. Exclude overlaps with 16A scored facts by deterministic fact keys only, without accessing scores. Check disjointness across task groups as well as within them. Do not claim novelty relative to historical MS2 training. Serialize split, renderer, tokenizer and stream hashes before launch.

- **Validation:** 32 paired worlds per task. **Final:** 128 per task, 512 total. The same 512 pairs recur across routes, parents, widths and conditions; these are not independent samples.
- **Training:** 5,000 updates per fit, following the original MS2 encoder step budget. Batch 32 questions: one pair per task × each of the four training constructions, using different worlds per construction within an update. Same fact/question stream, construction assignments and ordering for every width and parent; translations share semantics. 160,000 presentations per fit. Record distinct fact counts. Seed initialization by `1610000 + 100*parent_index + 10*language_index + width_index` in listed parent, EN/ES and ascending width order, zero based.
- Only train the encoder against the frozen separate-bank structured target: existing alignment objective plus mean validity-mask binary cross-entropy. No decoder answers, task correctness gradients or downstream tuning. FP32 AdamW, LR 0.0003, weight decay 0.01, global gradient clip 1. Check finite updates and record gradient norms at each width during the disposable pilot. Log loss, mask errors, pre-clip norm and validation C/N/P curves every 250 steps. A short pilot cannot establish long-run stability. Interpret results as width under this common recipe, not a capacity ceiling. Confirm native 256 target layout and objective parity with a synthetic fixture before launch.
- Use a single parallel cohort if a disposable pilot fits; otherwise agree on scheduling before launch. Measure peak memory, synchronized step time and checkpoint overhead. Keep the latest two verified resumable cohort boundaries, not every checkpoint. Proposed first save at 250, then at multiples of 500 and at exit. No automatic extension or best-checkpoint selection. Pause on nonfinite values or interruption; record incomplete fits, never silently drop a width. Review validation before the single authorized final readout. A jointly approved early close must be labeled and common across fits.

## Readout and interpretation

Primary: both questions answered correctly on **P**, using the frozen decoder's emitted identifier, averaged equally over tasks, parents and four language routes. Report the individual blocks and routes. For each width report C, N, P and the paired change **P − N**. Compare `(P − N) at width w` with `(P − N) at fresh 256` on the same pairs. A small penalty with low N and P is not robustness. Show **N − C** separately. Also break out P and its paired N comparison by question-only versus fact-and-question rewrites. Report per-task gains and losses, output-form fidelity and validation trajectories. Never combine controlled and natural accuracy into one headline.

To distinguish encoding from downstream reasoning, report exact predicted slot-mask accuracy and cosine alignment on target-valid slots, plus language-route accuracy on the subset where the same parent and decoder answered the structured pair correctly. Always report unconditional scores and subset denominators. If every width fails P, report the limitation rather than tuning on the test. If an advantage occurs in only one language, task or parent, say so.

Equal exposure is primary. Also measure forward/backward work by width on the actual padded training shapes, excluding frozen target generation and optimizer. Within each language use the width-64 full-run counted budget; retain the latest whole update not exceeding it per width, determined from the stream before fitting. Capture the exact encoder weights at that update even before step 250 or between saves. Carry them inside the rolling checkpoints, not as extra Drive generations. Label these as early snapshots, not convergence estimates. Record CPU/GPU, software, seeds, recovery decisions and wall time. No isolated throughput claims from concurrent training. A separate inference benchmark can wait for component selection.

**Decision:** identify the quality/cost trade-off and whether any width offers more phrasing flexibility without changing its partners. Retain 256 as a reference if results are mixed; do not require a larger encoder to win or every task to saturate to proceed to 16C. Any downstream fine-tuning is a separate experiment.
