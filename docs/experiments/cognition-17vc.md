# 17VC · Grounded vocabulary breadth and reference resolution

This is a synthetic **breadth** pilot, not the 500/1,000-word synonym contrast in
[17V](cognition-17v.md). The frozen partners cannot represent those many distinct
answer meanings. Vary the referents in a passage instead. No human-author claims.

For example, a red cup, a blue cup and a red plate are in three different rooms.
Ask about the red cup, then change only the color or noun. Both dimensions
are needed to identify the intersection. The encoder receives only a question
and a short passage, never an object index or resolved query. Training targets
assign local e0–e2 by fact order and v0–v7 to rooms. The shared core and two
16C decoders are frozen. Score the 16C N symbol sentences, not an external
lookup pretending to be learned room prose. The task admits exact phrase
matching; it does not by itself demonstrate lexical semantics or world knowledge.

## Frozen design

- Original bilingual bank in `scripts/s17vc_text.py`: 64 vs 128 objects,
  eight colors and eight rooms. Count NFC case-folded alphabetic training
  words from actual input, separately from object types and tokenizer sizes.
  Same union tokenizer; entirely untrained lexical embeddings in the base
  model are not a realistic open-vocabulary mechanism. Shared subwords, gender
  and plural/phrase cues can also help on unfamiliar nouns.
- Seed 170342. Hold room values, positions, questions and frames fixed between
  arms. Expanded replaces half the noun roles with a different concept in the
  larger bank. Every object has a reserved color, never trained together.
  Exclude evaluation shapes even after folding the new bank onto the old one.
  Each panel compares common objects, expansion objects, novel combinations and
  recombined wording. Rewrites share facts. Two answerable questions per world,
  then one decisive and one irrelevant room change to the first. Check by execution.
- Three MS2 parents (13100–13102), two languages, two arms. Clone the original
  16B width-128 initialization procedure (1610001 + 100 × parent index + 10 ×
  language index), not weights. Use 16B slot alignment and mask learning,
  5,000 updates, batch 32, padded length 64, FP32 AdamW LR 0.0003, decay 0.01,
  clip 1. Equal exposure and padded training FLOPs; track actual word counts.
  One T4, at most two hours of the additional 18-hour pool, no adaptive tuning.
- Validate every 500 on 32 worlds/condition using the frozen core's anchor
  classifier, not decoded text. Save every 500 on Drive. Following validation
  integrity review, score all 12 terminal models once on CPU on 128 worlds
  per condition. Primary contrast: paired exact-with-EOS gain/loss on expansion
  objects. Also report retention, response to edited evidence, structured and
  learned input anchor accuracy, query and room recovery, all four directions,
  and agreement vs both correct. Correlated starts and directions are not
  independent data. Move on to evidence QA after this contrast; do not tune on test.

With `PYTHONPATH=.:src:scripts`, compile `python scripts/s17vc_prepare.py PATH`,
then run `scripts/run_s17vc.py` via the 16B worker contract, study `s17vc`,
original MS2 parents. `s17vc_eval.evaluate` takes one start, its parent pack,
verified 16C terminal width-64 state dictionaries per output language and a
verified encoder state reader. `summarize` takes starts keyed by string index.
