# MS6 · Can retrieval-trained readers identify the relevant fact?

Owner: [COG-EXP-020S2H](../research/record/COG-EXP-020S2H.md)

**Exploratory screen, 24 December 2026.** After [S2G](COG-EXP-020S2G-protocol.md), distinguish explicit retrieval training from joint QA. No external search, learned readout, weight changes or GPU. All candidates supplied. One deterministic CPU pass per model, two threads, 30 minutes total including interruptions; stop on invalid inputs or numerical failure. Preserve completed results. No seed selection. Use local SafeTensors and [pins](../../reports/cognition/COG-EXP-020S2H-inputs.json), with no remote code.

## Independent channels

- [Multilingual E5-small](https://huggingface.co/intfloat/multilingual-e5-small): query and passage prefixes even in Spanish, mean over attended positions, unit normalization, cosine.
- [SauerkrautLM Multi-ColBERT 33m](https://huggingface.co/VAGOsolutions/SauerkrautLM-Multi-ColBERT-33m): use the shipped config rather than conflicting prose. Insert the query/document marker after CLS, expand queries to 32 with mask tokens excluded as attention keys but retained in scoring, cap documents at 300, remove listed document punctuation and padding, project to 128, normalize each token, sum each query token’s highest document cosine. Reimplement the PyLate-style scoring path locally; no assumption of bit parity with third-party libraries.
- S2D frozen mDeBERTa final content-token mean with cosine as an off-task control, **not** its native QA head. Lexical reference: count shared unique casefolded word tokens. Encode each distinct document once per language before questions. Never condition documents on queries.

## Same inputs, three tests

Use the 16 S2G held-out name pairs in each language, two questions per name (quantity received and signing date), both earlier wording variants. Familiar and new refer to S2G, not these checkpoints’ training. No extrapolation to fresh prose. For each of 64 queries per wording rank:

1. All 32 bare names, diagnostic only.
2. Four individual facts: each name paired with each property. Report strict top-1 and wins against the same-name and same-property distractors. An additive overlap rule can solve this.
3. Two alternative passages containing the exact same words. One person receives bolts and one signs; swap the names between facts, leaving values and predicate order fixed. Only one passage supports the question. Repeat with both sentences reversed. Report strict wins, ties and mean signed target-minus-distractor margin within model, all four questions correct by order and all eight per family. Ties fail. Score name-only and predicate-only controls too. Their missing input forces conflicting labels; family success is impossible. Balanced binary chance is 50% per decision, not a null model for correlated families.

**Decision:** Consider a frozen retriever for a subsequent binding test only if in both languages on the changed wording it ranks at least 48/64 individual facts first, wins at least 96/128 swapped comparisons with positive mean margin and beats lexical and partial controls on complete families with at least 8/16 correct across both orders. Otherwise distinguish evidence selection from relational binding. Report all arms, no tuning or automatic next study. No claim about exact value extraction, abstention, compression or independent partners.
