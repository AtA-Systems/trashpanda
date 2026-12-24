# MS6 · Can unmarked passage states answer later questions?

Owner: [COG-EXP-020S2E](../research/record/COG-EXP-020S2E.md)

**Exploratory gate, 24 December 2026.** [Decision](../research/record/COG-J-088.md). Use the same frozen mDeBERTa SafeTensors and tokenizer as [S2D](COG-EXP-020S2D-protocol.md), local CPU only, no additional corpus or checkpoint search. One comparison, two threads, one process at a time, up to two hours elapsed for encoding and fitting including any interruption. Reuse complete caches and results only; no seed replacements or tuning. Stop on invalid inputs, nonfinite outputs or insufficient resources.

## Inputs and exposure

The fixed generator in `scripts/ms6_s2e.py` is the specification. No passage annotations, private documents, human labels or pre-enumerated semantic fields in the message. Encode every distinct passage for a language once before encoding its questions and options. Remove special and padding tokens; cache all final states in FP16. No adapter training on the reader. Later encode each question and each candidate string on its own, mean over content tokens. Neither passage encoder nor receiver gets spans. The receiver cannot retrieve source text, token IDs, offsets, task labels, variant numbers, filenames or gold labels as features.

One decision chooses between two candidate strings or insufficient evidence. This is a **recognition** test: it provides alternatives without pointing to them and does not test open-ended value recovery. The native reference instead sees question and passage jointly and must extract an exact answer or abstain under the fixed S2D decoder. Score it separately, not as an upper bound.

Five equally weighted tasks: sender/recipient, affirmed versus negated actions, pronoun-linked actions with assumed name genders, quantity binding and ISO date binding. For each language and task use 40 fit and 16 assessment families. Each includes an original, swapped assignment, stable paraphrase and two evidence removals. Ask two different questions about the same message; each removal should change only one answer to unknown. Dates and quantities retain distractors. Names, values and question wording are disjoint between fit and assessment; predicates, design patterns and paired translations recur. Names repeat across tasks within split. Constructed prompts can have lexical and gender shortcuts. No real-prose or native-speaker qualification.

## Independent readouts

Fit full states, one unweighted mean over the same states, and question plus candidates without passage. Use identical option-symmetric receivers and update counts, cross-entropy over two shared-scorer logits and a zero null logit. Four attention heads with query/option similarity terms inside the receiver only. Center with the fit passage-token mean (zero for no passage), normalize to square root of width; freeze preprocessing for transfer. No task metadata or span selection. Use seeds 11, 23 and 47, 16 epochs of AdamW at 0.001, decay 0.01, clip 1, shuffled batches of 64 including the remainder. Score terminal weights only. Fit separately within language and also apply each English receiver to Spanish with no refit. No training on assessment questions.

For each full and mean receiver repeat inference with ten fixed within-family passage permutations (101–110); move both questions' message together, leave options and labels unchanged. Fixed points are allowed. This preserves task, vocabulary and answer choices, unlike random unrelated text. Compare against the no-passage arm too. Mean and full are diagnostic extremes with unequal bandwidth. Count 1,536 bytes per FP16 state excluding framing, question and option channels. Neither is a deployable budget claim.

## Decision

Primary: both answers correct on **all three** of original, assignment swap and paraphrase. Count families, not individual prompts. Average over 80 test families then three fits per language, not 240 independent families. Separately report original-and-swap, all ten decisions, correct abstentions on the 160 removals, and the 160 paired still-supported decisions. Use descriptive counts and seed spread; topics and names repeat.

Only recommend a learned compression comparison if in **each** within-language evaluation full states (1) exceed both no-passage and average shuffled full states on primary accuracy for every task, (2) beat the mean by at least 10 percentage points overall and (3) exceed 50% separately on abstention and retained support. Treat this as a pilot decision, not significance or MS6 qualification. If mean matches a strong full readout, check harder binding before adding complexity. If full is weak, inspect evaluator, question encoding and data; failure does not prove absence of meaning. English-to-Spanish transfer is descriptive, not an independent partner swap. No pointers, LoRA, core, learned slots or changes to [S2A](COG-EXP-020S2A-protocol.md) or [S2B](COG-EXP-020S2B-protocol.md).
