# MS6 · Is the named subject recoverable from question states?

Owner: [COG-EXP-020S2G](../research/record/COG-EXP-020S2G.md)

**Exploratory diagnostic, 24 December 2026.** Reuse [S2F](COG-EXP-020S2F-protocol.md) quantity and date questions. Can a receiver match the explicitly mentioned name to its standalone representation? This is supervised surface identification, not unprompted extraction, value binding or real-prose qualification.

## Exposure

For each language use 80 fit names, each requested once per task (160 questions). Test on 32 different names, each requested once per task under familiar and changed templates (64 questions per wording). Do not multiply by passage variants. Names share prefixes within each pair. Check that exactly the target name occurs literally in each question as a text-only reference. No text, passage, marked span, boundary token, task label, position index or raw token ID enters the scorer. Candidate banks contain all names in the split. S2E messages are pinned by hash; re-encode only the 64 familiar questions per language for which S2F saved no token states. No changes to mDeBERTa.

## Comparisons

Subtract separate question and name centers (each the mean of fit string means), normalize each resulting vector after projection. Compare a single question mean to individual question tokens using the same pooled standalone candidates. For tokens take the maximum cosine across query positions. Additionally test untrained token matching on both sides, averaging maxima over candidate tokens. Padding and special tokens excluded. Maxima can favor length; punctuation is retained. Report direct centered cosine and three independent fits per main arm. One shared bias-free 768-to-64 linear projection for queries and names, identical initialization by seed (11, 23, 47), full-batch cross entropy over all fit names, logit multiplier 16, 60 AdamW steps, LR 0.001, weight decay 0.01, clip 1. No tuning. Also compare signs of cosine between paired question differences and paired standalone name differences (uses both questions jointly, not a deployable receiver).

## Decision

Primary: top-1 among 32 names on changed wording, averaged across seeds per language. Also report reciprocal rank, strict partner wins, both questions beating the partner, familiar wording and fit. Ties fail; use worst tied rank. Chance references 1/32 and 1/2. Same names recur across tasks, languages, seeds and wording: descriptive only. The screening target is at least 75% top-1 and 90% partner wins in each language on changed wording. If pooled clears it, prioritize binding over an assumption of pooling loss. If only tokens clear and lead pooled by at least ten points in both languages, prefer a controlled token-level binding comparison. Otherwise inspect template sensitivity and standalone matching before scaling. No automatic follow-up. Two CPU threads, 15 minutes, no GPU, no reruns for performance. Stop on invalid inputs or nonfinite results.
