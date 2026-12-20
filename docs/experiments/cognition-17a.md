# 17A · Does more varied wording improve comprehension?

**Draft for review. Not a run authorization.** This and [17B](cognition-17b.md)
can proceed independently. Test a training-data change on the current Bridge
interface, not general reading, open vocabulary or a replacement core.

## Comparison

| System | Limited | Diverse |
|---|---|---|
| Bridge | A1 | A2 |
| Bilingual encoder–decoder Transformer | A3 | A4 |

Primary contrast: A2 minus A1 on independently phrased passages **and** questions.
A4 minus A3 is the corresponding end-to-end contrast. Report both, their
difference and all absolute scores. Do not interpret a cross-system difference
as the effect of modularity alone.

- **Bridge:** freeze each of the three original MS2 cores, its structured anchor
  and its two terminal width-64 16C decoders. For each arm train new width-128
  EN and ES encoders independently with the 16B slot and mask objective. Do not
  warm-start from an encoder already exposed to one wording bank. Decode in
  natural style using the same answer slots for both output languages.
- **Control:** one bilingual Transformer per start and arm, trained from scratch
  by non-padding token cross-entropy including EOS. Four pre-norm encoder and
  three pre-norm decoder blocks, width 160, four heads, FFN 640, ReLU, zero
  dropout, final layer norms, distinct learned source/target embeddings and
  untied output projection. Add a source-language tag and a decoder-local
  language start; no target-language hint to the encoder. Reuse the encoded
  source for both greedy outputs. Use the unions of both 16B input and both
  16C output vocabularies plus two language tags in each. Learned positions
  97/8. With 98/48 tokens the proposed control has 2,523,568 parameters versus
  2,524,362 deployed in Bridge. Recount on instantiation. Report active-route
  and trainable counts separately. Neither pretrained effort nor access to
  structured supervision is matched. The control is a reference, not a ranking.

## Data contract before any fit

Use 16B graph and variable operations, bounded identifiers and the same natural
16C answer sentences. For each of graph/variables × EN/ES, construct a common
bank of three paired fact/question constructions (start from N0–N2) and nine
additional independently written alternatives. Limited uses the common three;
diverse uses all twelve. Use the same authors for the common and expanded
training bank where possible. This is one contrast, not a dose sweep.

Reserve separate validation and final authors for each language; neither sees
training wording or the other panel. Give them task semantics, normalized token
inventory and examples of structured worlds, not model outputs. Require at least
two independent final writers per language, two constructions each per domain,
balanced across tasks. Keep paraphrase siblings, translations and normalized
construction skeletons together across languages. A second bilingual reviewer
checks meaning, idiomatic wording, ambiguity and duplicates. Do not describe
one generator using different prompts as independent authors. If authors are
unavailable, label any synthetic dry run as such, not the confirmatory study.

Freeze bank IDs, author groups, permissions, construction assignments and hashes
before fitting. Audit **actual** token coverage per language in both arms, not
just tokenizer membership. No unknowns, truncation or new words; cap at 96
including BOS/EOS. Revise banks before freezing if needed. Balance tasks,
answers, path lengths, fact order and construction frequency within arm (up to
rounding); report token and length distributions. Do not confound rare-word
coverage or a longer context budget with construction variety.

Generate new deterministic worlds (seed 170142), exclude 16A–D scoring keys,
then reserve validation and final keys before generating new training data.
Hash canonical facts and keep each world, its edits and both languages within
one split. Audit overlaps with historical training separately: finite one-hop
facts recur. Novelty here means wording, not universal fact novelty.

## Budget and readout

- Three blocked starts indexed 0–2 (Bridge parents 13100–13102; Transformer
  independent starts). Seed 1701000 + 10 × index + module offset (0 EN, 1 ES,
  2 Transformer); clone initialization within each limited/diverse pair.
- Proposed ceiling: 5,000 updates, each with 16 paired worlds (four per task),
  both questions in both source languages. Each encoder gets 32 inputs; the
  control gets the same 64, each assigned one target language, balanced within
  task and source. Identical order and targets across diversity arms. FP32
  AdamW, LR 0.0003, decay 0.01, clip 1, no scheduling. This is 12 encoder fits
  and six Transformer fits. No automatic extension or best-start selection.
- Primary comparison at equal input exposure. Before training, count forward
  and backward FLOPs over the prepared stream using the 16B counting convention.
  Sum the two encoder costs per Bridge start. Also retain the last complete
  step at or below the smallest full-run cost across arms. Report actual
  presentations, token counts, pre-clip norms, loss, time, peak memory and
  checkpoint overhead. Count frozen target preparation separately. Do not
  conflate different training losses, FLOPs or concurrent wall times.
- Validate every 500 steps on 32 pairs/task. Review all fits before a separate
  one-shot final readout on 128 pairs/task, four directions. Use the same
  ordered pairs for familiar common wording, question-only changes and full
  rewrites. For each world's first question edit one decisive fact to change
  the answer and, separately, one irrelevant fact to preserve it. Verify both
  edits by execution. Hold wording and question fixed. No test-driven tuning.

Primary score: both answers exactly correct in meaning and requested form with
EOS. Macro-average directions, tasks and starts. Show each start and direction,
paired gains/losses, per-author results, form vs meaning, and a paired world
bootstrap interval (resample worlds within task, keeping routes and edits
together; not an interval over authors or training seeds). Report original and
edited answers both correct for relevant and irrelevant changes separately.
Measure decoder agreement on valid canonical meanings, counting invalid outputs
as disagreement; also report both correct. Agreement alone can reward shared
errors. For Bridge log mask accuracy, representation alignment and structured
input vs encoded-input core accuracy to locate failures.

**Interpretation, not advancement gates:** look for positive full-rewrite gains
across starts without losing more than five points on familiar wording. Show
75% full-rewrite accuracy and 90% decoder agreement as aspirational references.
If only the control improves, examine where encoded slots and core answers
first diverge. If neither improves, audit the wording, supervision and learning
curves before blaming scale. Do not silently unfreeze the core or expand the grid.
