# 18B · Reader interface setup and CPU rehearsal

**Training freeze, grounded-v2.** This implements the stream, eight model
configurations and local checks for the [18-series comparison](cognition-18.md).
The 5,000 batches are a ceiling, not completed optimizer updates. `run_s18b`
only exercises disposable dummy state. The separate `train_s18b` worker trains but never scores the panel. Use the terms *categorical* and *hybrid* only for the
payload contrast below, not for an unstructured or unsupervised language model.

## Rebuild from the project root

Use the project's research environment (tested with Python 3.12, PyTorch
2.15.0 CPU and tokenizers 0.23.3). Use fresh destinations. Build the bank first
if absent; do not regenerate the Luna prompts. No credentials, public QA data,
`.local/` scripts or compute service are needed.

```sh
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B scripts/s18_bank.py prepared/s18-bank  # if absent
uv run --no-sync python -B -m scripts.s18b_prepare prepared/s18b-v2 --steps 5000
uv run --no-sync python -B -m scripts.run_s18b prepared/s18b-v2 \
  --rebuild-with-bank prepared/s18-bank --out runs/s18b-setup/v2.json
uv run --no-sync python -B -m pytest -q tests/test_s18b*.py tests/test_train_s18b.py
```

The stream is a CPU `weights_only` torch file with a separate `manifest.json`.
Pin the manifest and study source before use. Compare logical hashes of tensors,
tokenizer, codebook and ordered groups, not just the torch archive. `--rebuild-with-bank`
verifies deterministic regeneration. Without it the loader checks consistency,
not authenticity. The rehearsal records parameters and counted forward/backward
work and requires identical CPU state after a serialized AdamW replay for each
configuration at starts 18001–18003. Two artificial steps (second repeated),
LR 0.0003, per-component norm cap 1, no real examples or retained optimizer state.
No assertion of GPU determinism, convergence, accuracy or runtime follows.

## Training-only stream and exclusions

`s18b_data.batch(step)` uses an independent `18B:train:<step>` RNG, 16 paired
scenarios per step, raw EN/ES surfaces with one fact graph and one question graph.
Each batch contains 4 locations, 2 handovers, 2 activities, 2 comparisons,
1 sense question, 1 indirect context, 2 clues and 2 actions/reasons. These are
exposures, not necessarily distinct worlds. Handovers and activities require
binding participants; positive, negative, missing and conflicting locations
appear with shuffled facts. Direct age/weight comparisons use both directions;
no transitive chains are taught. The broad location mix still allows elimination.

Reserve [18A](cognition-18-bank.md) unordered name pairs across tasks and each
location object's room-pair combinations, including grouped edits. Individual
words and isolated assertions can recur. Do not use confirmation responses for
selection. The pinned 18A integrity pass checks normalized input overlap, token
capacity and identical bags after tokenization; **no model receives a bank item**.
The canonical surface for an answer sequence cannot depend on its passage.
Preflight checks this as well as identical supervision for repeated passages and
questions considered separately. The public human bank is not a training source.

Train the union byte-level BPE and estimate the fixed concept codebook on the
first 256 training batches only. Inputs use NFC case-folded words with punctuation
separated; source and question each have a 160-token ceiling including BOS/EOS.
The text targets preserve case and allow 32 generated tokens including EOS.
A missing EOS, invalid code sequence or overflow is an error, not a shorter answer.
Do not use the prefix as a separate development set. In fold calibration, disclose
this common training-only vocabulary/codebook preprocessing; the fold exclusions
apply to learned partners, not to the shared inventory.

Book, study, cocina and banco receive direct sense questions; watch, bank, vino
and vela do not. The latter appear in ordinary day/person contexts, with indirect
semantic labels, and their **meanings** appear in separate clues. Not zero-shot
word learning. A paired language may express an unambiguous counterpart. Preserve
language-specific diagnostics. Training questions and generation templates are
not evidence of understanding natural prose.

## Wire v1 and training boundaries

- Seven fact records plus one reserved query. A record contains `(predicate,
  agent, theme, color, recipient, place, polarity, value)`. Each field uses 128
  dimensions, two per slot, four slots per event, 32 × 256 overall. One lexical
  use per person, one snapshot. Empty records and all their fields are zeroed;
  no ordering metadata, frame IDs or raw words on the wire. Facts and questions
  are encoded in separate calls with shared weights for each language.
- `at` requests an object's room, `give` its recipient, `study`/`cook` the
  activity location, `sense`/`note` a meaning, `context` a person on a given
  day, comparisons a person. `do` supports action, reason or both. Positive and
  negative evidence conflict only within the requested projection. The rule in
  `s18b_data.resolve` creates gold labels and a diagnostic, not reader answers.
- Use one to four content units plus an end decision. Concept IDs 0 and 1 are
  blank and end. Only units preceding the predicted end reach the decoders;
  a malformed sequence erases the answer. Language-specific decoders consume
  the identical answer from a single pass. `System.read` takes only text tokens
  and input language. `System.diagnose` is a separate predicted-slot diagnostic
  with an optional giver/recipient intervention, never a fallback.
- Geometry checks saturate all fields and all four answer units. A separate
  synthetic schedule fixture exercises closing time, an offset, cause and
  reference links. **This is capacity, not 18D support.** The stream has 118
  IDs including the two reserved codes, leaving ten IDs. More than seven facts,
  a larger concept inventory or unsupported semantics require a reviewed schema
  change before expansion, not truncation. No direct compatibility with 17D.

## Arms and accounting

| Key | Treatment |
|---|---|
| `categorical` | Hard predicted IDs, fixed one-hot role payloads. |
| `hybrid` | Same hard predictions; continuous, frozen training-derived payloads. |
| `equality` | Categorical with an explicit matrix of fact/query role matches. |
| `no_sense` | Categorical without direct value loss on `sense` records; other labels retained. |
| `text` | Shared conventional Transformer, bilingual target selector and same auxiliary field labels. |
| `question` | Question GRU only. |
| `bag` | Question GRU plus unordered passage token counts. |
| `position` | Padding occupancy only; a length baseline, not a general syntax probe. |

Hybrid estimates a record co-occurrence matrix from unigrams per event or answer,
with an identity self-count, frequency scaling and unit normalization. No cross
products between inputs and answers. Empty is the zero vector. Both representations
are required to round-trip every prepared record. The experiment varies the
geometry of a supervised code, **not** whether the encoder discovers the schema.

For the modular arms use independent field, content and text cross-entropies on
separate computation graphs. Ignore padding after EOS and non-predicate fields
of absent records. Pair initial weights across primary arms. At one exposure step
each passage is read in both languages, the graph once and each output text once.
The text control alternates the target mapping with a balanced deterministic
per-step permutation and uses field plus text loss. Compare generated meanings,
not auxiliary loss or latent IDs. The restricted predictors emit content IDs;
keep these diagnostics separate from actual generated text.

The `s18b_ground.grounded` wrapper changes one sense question to a nonhomonymous
clue each step, rotating over all four targeted words. Both meanings of each receive
1,250 clue facts; the shared financial institution meaning also receives bank labels.
Thus `no_sense` removes the sense-row value loss without removing positive
encoder supervision for its output vocabulary. It is **not** a test of entirely
unseen meanings. Context labels for other words remain in both conditions.

The calibration utilities require predictions on each of three training-group
folds from partners fit on exactly the complementary groups. Use one group for
all permutations/queries over the same people or colored object set. `fit_noise`
checks the declared sets; the operator must verify actual fit lineage. `corrupt`
uses position-specific confusion counts including termination, matched random
draws and erasure on invalid content. Independent samples cannot preserve joint
error structure. The decoder never receives a corrupt answer paired with correct
text. Blank predictions fail closed at inference. Removing answer-channel noise
supersedes the initial design: a decoder must faithfully express a swapped core's
meaning, not learn to guess a prior core's intended answer.

## GPU training freeze (no evaluation permission implied)

Use `scripts/train_s18b.py` with `PYTHONPATH=.:src:scripts` and the existing
`run_s16b` stream/ack protocol, hash-pinned prepared stream, empty `{}` parent
and immutable plan (`study=s18b`). Grounded-v2 manifest SHA-256:
`64c03a047c1889523dd9b0b1261ef26aafab76421e745dbe02f6036ec85311d8`.
No public data or 18A examples in the training tensors. Single T4, Torch
2.14.1+cu130, FP32 deterministic math attention, 21,600 s including release.
One disposable optimizer replay/timing pilot across all arms and the fold fitter;
require durable pilot verification and remaining time > 1.35 × projected compute
plus 3,000 s. No dropping arms or extending the deadline. No automatic relaunch.

- Three sequential starts 18001–18003. Each trains all eight arms on identical
  ordered batches for 5,000 updates. AdamW 0.0006, other defaults, foreach off,
  no dropout or schedule, clip norm 1 per independent net (one net for text).
  Sum isolated losses, equal text and field terms averaged over both sources for
  text, average language losses for shortcuts. Two extra independent clean cores
  start identically to the primary cores; reuse their identical language partners.
- Per start calibrate on the fixed first 2,500 training batches, held folds of
  12,244/14,424/13,332 rows. Each fresh pair of encoders trains 1,850 batches
  of 16 in stream order over the complementary groups, cycling after exhaustion.
  Separate full and reduced-supervision fits. Share full encoder counts across
  categorical, hybrid and equality (identical encoder initialization/objective).
  Two EN and two ES draws per batch on disjoint random rows, remaining 12 clean;
  matched order seed start + 18042 and language offsets 1/2. Channel support,
  errors, order hashes and timing recorded; retain full count tensors.
- CPU PyTorch 2.15 math-SDPA counter on v2 padded shapes: bilingual encoder
  train 6,905,585,664 and prediction 2,301,861,888 FLOPs/16; primary reader
  7,456,184,320; text 17,856,875,520. Preserve text steps 2,087 (model only) and
  4,556 (charge one complete calibration to a standalone primary: 5,550 fit and
  2,500 prediction batches); floor to whole updates. Training FLOP limits are
  these fixed operations × batch counts, not wall time. Separately account for
  shared calibration, auxiliary clean cores, CPU codebook/preparation, pilot,
  checkpoints and transfers; do not equate counted FLOPs with total system cost.
- Review every 100 steps for finite losses and optimizer cursors. Save after each
  calibration and each 1,000 main updates, retain two latest durable generations.
  Cursor counts batches across starts. Active saves include optimizer states;
  closed starts retain terminal weights, sensitivity and matched weights only.
  A restore requires same plan, hardware, manifest and verified boundary, original
  deadline and confirmed prior release. Stop on failure; no restart on scores.
- No development selection or confirmation scoring during this GPU run. Human
  sanity signoff and scorer calibration remain gates for the separate locked
  readout under the [parent protocol](cognition-18.md). No 18B-S or later stage.

## Development-only diagnostic after verified training

Human judgments are not prerequisites for a literal string comparison.
This is not the calibrated semantic score or a certification. Do not read the
confirmation files. Use `scripts.s18b_dev.evaluate(pack, bank, fetch, dest)`
with the verified grounded-v2 CPU pack, `Path` objects for the bank and fresh
output directory, and a function returning the restored terminal payload for
`<seed>-<arm>`. CPU eval mode, math attention, two threads, greedy decoding,
no repairs or synonym mapping. Compare the complete `decode_text` string with
the pinned target. Every target must have a training realization. Malformed or
empty output fails. Restricted predictors use their canonical unit instead of
a generated answer. Retain the two text matches and two clean-core sensitivities.
For the main modular outputs record core decisions on the same pass, and run
the evidence resolver separately on the predicted fields, never as a fallback.

Run `python -m scripts.s18b_dev <dest>` once after the 36 files are complete.
Require both members correct, average over families and starts per route;
resample paired worlds within family, not individual examples. For changed bag
pairs the fraction with two distinct valid outputs bounds accuracy from above
for a deterministic answer-only meaning map. Identical answers cannot denote
two different targets. This bound is not the measured semantic accuracy.
Use `scripts.s18b_boundary.diagnose(model, pack)` only on the last 256 **training**
rows for component checks. Swapping affects handover facts only and the reported
row denominator includes unaffected rows. Do not treat this as generalization.

After observing poor development accuracy, isolate the source with the exploratory
`scripts.s18b_oracle.oracle_inputs(bank, pack)` and `isolate(model, inputs)` for
both primary arms. On changed bag pairs only, recover both semantic graphs from
the original world bindings and check every answer with the independent resolver.
Replace the facts alone, query alone or both before calling the same frozen core.
Report paired exact **content** IDs, not generated text, and verify the untouched
prediction reproduces the core accuracy recorded in the first pass. The gold
conditions are interventions, not deployable readers or evidence of free-form
reasoning. Exact grid checks ignore fact order but require every field.
