# MS6 · Grounded answers with frozen language partners

Owner: [COG-EXP-020S4](../research/record/COG-EXP-020S4.md)

**Proposed.** Require [reader selection](COG-EXP-020S2B-protocol.md) and [writer isolation](COG-EXP-020S3-protocol.md). Verify frozen hashes before and after each fit. Use [S2 partitions](COG-EXP-020S2-protocol.md). No search, partner gradients, language flags, pair-specific adapters or target-language thresholds.

## Family design for S4 through S5

A native speaker asks a natural question about an unedited real passage. Supply three independently encoded passages in randomized order with plausible high-overlap distractors. Hold the question fixed across original, changed answer, meaning-preserving paraphrase and removed support with candidates still mentioned. Add a naturally unanswerable question to detect editing shortcuts. Also vary the requested role while holding passages fixed. Include negation, reference across sentences, new entities and long contexts. Score unedited prose separately from controlled edits. Two independent annotators label acceptable values and minimal support sets; adjudicate disagreements before scoring. Record agreement, exclusions and ambiguity. No fixed answer inventory.

## Two core fits per retained interface and start

Train the same small selector architecture (proposed ≤2M parameters including input projection, ≤10,000 updates per fit) on **actual frozen-reader messages**, not idealized event records. Output supporting sentence IDs and an answer message for S3, or abstain without citations. Provide the same sentence boundaries to all formats and charge them. A pointer resolves only after selection; without a table the core must emit the value itself. Reuse one decision for both writers.

1. **English-only core:** tune checkpoint and refusal threshold on English development only. Lock before Spanish evaluation. Spanish language training and any coordinated anchors are disclosed; only core supervision is English-only.
2. **Bilingual reference:** equal language shares at matched examples and work. Changing the English dose changes coverage, so differences do not isolate the language alone.

## Locate errors

Report [S5 outcomes](COG-EXP-020S5-protocol.md) by route. Reorder distractors, remove evidence, scramble messages and compare question-only and payload-only controls. For typed records cross predicted and correct query and facts. Latents have no unique gold vector: instead substitute a verified equivalent paraphrase on one side at a time, supply the correct evidence choice separately, then supply the gold answer to the writer. Check predicted value before expression. Count paired repairs and regressions; paraphrase sensitivity does not establish a unique cause. A dropped premise causing refusal on a supported question is an error.

Advance each arm independently only if every route and start reaches S5 point targets on ordinary inputs. A bilingual pass can proceed without transfer. If the hybrid needs adaptation or fails counterfactuals, drop that claim and retain a qualifying simpler arm. Stop if none qualifies. Lock the candidate list before [replacement](COG-EXP-020S4A-protocol.md) or confirmation.
