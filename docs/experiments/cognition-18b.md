# 18B · Reader interface setup and CPU rehearsal

**Setup, not a training authorization.** This implements the stream, eight model
configurations and local checks for the [18-series comparison](cognition-18.md).
The 5,000 batches are a ceiling, not completed optimizer updates. `run_s18b`
only exercises disposable dummy state. There are no trained 18B weights or reader
scores in this setup. Use the terms *categorical* and *hybrid* only for the
payload contrast below, not for an unstructured or unsupervised language model.

## Rebuild from the project root

Use the project's research environment (tested with Python 3.12, PyTorch
2.15.0 CPU and tokenizers 0.23.3). Use fresh destinations. Build the bank first
if absent; do not regenerate the Luna prompts. No credentials, public QA data,
`.local/` scripts or compute service are needed.

```sh
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B scripts/s18_bank.py prepared/s18-bank  # if absent
uv run --no-sync python -B -m scripts.s18b_prepare prepared/s18b --steps 5000
uv run --no-sync python -B -m scripts.run_s18b prepared/s18b \
  --rebuild-with-bank prepared/s18-bank --out runs/s18b-setup/verified.json
uv run --no-sync python -B -m pytest -q tests/test_s18b*.py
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
2 sense questions, 1 indirect context, 1 clue and 2 actions/reasons. These are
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

The calibration utilities require predictions on each of three training-group
folds from partners fit on exactly the complementary groups. Use one group for
all permutations/queries over the same people or colored object set. `fit_noise`
checks the declared sets; the operator must verify actual fit lineage. `corrupt`
uses position-specific confusion counts including termination, matched random
draws and erasure on invalid content. Independent samples cannot preserve joint
error structure. The primary run needs both event and answer channels. An omitted
calibration argument selects the **clean sensitivity path** only. No measured
partner errors are available until training. Do not silently substitute clean
inputs for calibrated comparisons.

## Before a real run

The [parent protocol](cognition-18.md) governs all gates and the proposed six-hour
ceiling. CPU per-step FLOPs are shape-based PyTorch counter estimates, not a
complete compute budget: separately charge preprocessing, learner calibration,
saves, evaluation and release. Before spending, obtain authorization, time a
bounded hardware pilot, freeze the fit schedule and matched-work snapshots,
implement the allocation/checkpoint operator and validate fold lineage, human
sanity review and scoring rubric. Do not select or tune on confirmation. MS5
core swapping and a trained interactive reader are later stages.
