# 17D · Independent bounded bilingual evidence reader

**Synthetic engineering pilot.** Identify a colored object in three location
statements. Answer in English and Spanish, or report that no matching fact is
supplied or that matching statements disagree. This is a deliberately narrow
new reader, **not** a drop-in replacement for the MS2 core. Neither the training
nor the demo establishes comprehension of independently authored passages.

## Architecture and experimental controls

- Use the 128 objects, eight colors and eight rooms from 17VC. Input is raw text;
  the only upstream segmentation is three period-ended statements and a question.
  Each language has one independent width-128 transformer block shared across
  its four sentences, trained to identify noun, color and room fields. Supervise
  no room on the question. Hard categorical predictions occupy four valid slots
  on a 32 × 256 wire, with fields in dimensions 0:128, 128:136 and 136:144.
- The new shared core has explicit noun and color equality features. It learns
  a scalar weight for each fact from those two features and classifies the sum
  of weighted one-hot room vectors. It does not see text or gold target indices.
  This inductive bias is intentional; general relational reasoning is not tested.
  A separate rule baseline considers only exact matches on **predicted** slots,
  counts distinct rooms and returns a room, missing or conflict. Compare with
  the learned core on oracle slots and an oracle answer supplied to each decoder.
- The learned core emits one of ten codes; its one-hot code scaled by 16 occupies
  the first answer slot. Separate width-64 decoders learn short natural responses
  from clean answer codes, never the passage. Run the shared core once per query
  and swap decoders on exactly the same answer wire. No joint gradient updates.
  Geometry, not semantic checkpoint compatibility, is inherited from MS3.

## Frozen plan

Seed 170442. For each of three starts, train five independent modules in order
`enc_en`, `enc_es`, `core`, `dec_en`, `dec_es`. Seed 1704000 + 10 × start index
+ zero-based module index. One T4 at most three hours of the additional 18-hour
campaign, 3,000 updates each, batch 32. FP32 AdamW LR 0.0003, decay 0.01, clip 1.
Field, answer-class and teacher-forced token cross-entropies respectively. No
checkpoint selection, tuning on final scores, or automatic extension. Record
loss and pre-clip norms every 100, validation and saves every 500. Retain
all starts including failures. Work counts cover training forward/backward,
not optimizers or validation. Ten codes and a very small vocabulary limit
what these scores can establish. No parameter-matched 17D superiority claim.

Each update has 20 supported, six missing and six conflicting questions. Reserve
validation/test facts with edits together across languages and wordings. Hold
one color per object (`object index % 8`) out of training. Use two training
frames and two additional recombinations of the familiar clauses for wording
validation and final respectively. Validation: 32 groups per condition. After
integrity review, evaluate on CPU once with 128 groups per condition (common,
held-out object/color conjunctions, wording). Wording reuses common worlds.
Do not count those or cross-language routes as independent replications.

Each group measures direct retrieval, switched question, changed relevant room,
changed irrelevant room, missing conjunction with both parts individually present,
query-specific conflicting evidence, repeated consistent facts, and a conflict
about another item. Keep all eight slices. Primary: both original and decisively
edited questions answered exactly with EOS, separately for each route. Report
missing vs conflict separately, incorrect refusals, unrelated conflicts and
both languages correct. Score all three starts and both directions per language.

## Reproduction and 17E interface smoke check

With `PYTHONPATH=.:src:scripts`, run `python scripts/s17d_prepare.py DIR` and use
`stream.pt` as `prepared.pt`, `empty.pt` as `parents.pt` in the 16B training
contract, study `s17d`, worker `scripts/run_s17d.py`. Use `s17d_eval.evaluate`
with a verified terminal fit reader keyed by `{start}-{module}` and pass a dict
of results keyed by string start to `summarize`.

`scripts/read_s17d.py` accepts a verified CPU inference mapping of these keys to
state dictionaries. Call `run(load, start=0)` for a private interactive session.
The interface validates supported syntax; it does not support free text. Use
start zero by default, not the best start. Smoke-test all starts on the same
fixed examples, separately from final scoring. Treat rejection of out-of-scope
syntax separately from learned abstention. **17E remains open** pending fresh
independent-language testing beyond the controlled grammar.

Smoke fixtures: in each language, place the blue book in the study, red book
in the kitchen and blue cup in the garage. Ask about the blue book and the
red cup. Separately move the blue book to the basement, then independently
replace the original red book with a blue one. In both variants ask about the
blue book. This exercises mixed familiar surface forms, not a fresh test set.

Parameter totals in module order: 241,168; 241,680; 2,571; 86,421; 86,679.
Counted operations per update in that order: 3,751,280,640; 3,751,280,640;
485,376; 215,449,600; 215,646,208 (PyTorch FLOP counter, math attention).
Use `OMP_NUM_THREADS=1` during preparation. For a local single example:

```sh
PYTHONPATH=.:src:scripts python scripts/read_s17d.py EXPORT.pt --lang en \
  --passage 'The blue book is in the study. The red book is in the kitchen. The blue cup is located in the garage.' \
  --question 'Where is the blue book?' --output both
```

Independent follow-up: freeze new material from native writers blind to model
predictions, keep authors and worlds disjoint from development, independently
adjudicate answerability and contradictory evidence, and log grammar rejections
against **all** submissions. Evaluate all four routes and all starts, including
rejections as end-to-end failures. Do not rewrite rejected items into supported
templates and present those scores as natural-language coverage.

### Pre-training compatibility amendment

The original T4 dummy pilot failed before its first optimizer update: the CUDA
spatial NLL mean reduction was unavailable under deterministic algorithms.
Keep determinism enabled. Flatten only the batch and sentence axes before
field cross-entropy; preserve each field's denominator and ignored query room.
Record a distinct worker pin (`scripts/run_s17d.py s17dr`) using byte-identical
prepared data, the same starts, validation and held-out plan. No training
snapshot or final evaluation was produced by the first pilot. Charge both
attempts, limit the replacement to two hours and require its deadline to fall
inside the original absolute three-hour limit. No change to evaluator or demo.
