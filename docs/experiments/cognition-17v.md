# 17V · Vocabulary acquisition and scaling

**Proposal, not a frozen training recipe.** Keep [17A](cognition-17a.md) at
its original vocabulary so construction diversity remains interpretable.
[17B](cognition-17b.md) tests literal transport, not word understanding.
17V is a separate input-language study, not a requirement to run 17B.

## Question and first contrast

How much new vocabulary can each encoder acquire while preserving familiar
comprehension and bilingual answer consistency? Start with 500 vs 1,000 word
forms per language. Count distinct NFC-normalized, case-folded lexical forms
actually present in training, excluding punctuation, special tokens and
identifiers; report tokenizer sizes and concept counts separately. Count
Spanish inflections as forms, not separate concepts. Match semantic coverage
across languages rather than requiring word-for-word translations.

Use nested reviewed word banks with a common core and a held-back expansion.
First restrict meanings to operations and answers that the frozen partners
can express. If 500 distinct meaningful forms cannot be supported, report the
coverage limit and revisit after passage encoding; do not pad with inert words,
random strings or names. Record source permissions and bilingual sense checks.

- Hold templates, facts, question order, target meanings and initial shared
  weights fixed. Replace common expressions with reviewed alternatives in
  the expanded arm. Use the same union tokenizer and embedding shape in both
  arms. Log frequencies and unknowns, not just the vocabulary inventory.
- Train independent EN/ES encoders for all three parent systems. Keep the
  core and decoders frozen within a comparison. Match question exposure;
  also compare at equal counted training work. Record active and total
  parameters, memory, time and any truncation. Measure historical Bridge
  separately; its smaller word bank is not a matched control.
- Reserve validation and final authors and facts before training. Test common
  words, newly taught words in fresh contexts, and unseen words separately.
  Do not score memorized spellings as evidence of semantic acquisition. Use
  minimal pairs where changing a content word changes the executable answer,
  plus synonym substitutions where it should not. Report per-language and
  per-frequency results, paired gains/losses and all four directions.

## Later stages and decisions

If the first comparison is interpretable, consider 2,000–5,000 forms, then
10,000+ or a distinct word-versus-subword experiment on identical text.
Subword inventory size is not word coverage. These are research targets, not
required thresholds or automatic continuations. Before training, freeze the
lexicons, representable concept set, split hashes, counts, model/tokenizer
versions, seeds, exposure and compute limits. Review validation before a
single final readout. Do not use final scores to choose a checkpoint.
