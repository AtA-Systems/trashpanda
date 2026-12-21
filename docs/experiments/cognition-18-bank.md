# 18A · Synthetic contrast bank v1

**Evaluation material, not a training stream or a reader result.** This implements
[the proposed 18A panels](cognition-18.md). It does not authorize a training run.
The [Luna pilot](cognition-18-synthesis.md) and [public human diagnostic](cognition-18-human.md)
are separate; neither file set is read when building this bank. The user's familiar
red-cup example appears only as a location regression in sanity, not as novel evidence.

## Rebuild without model or network access

From the repository root, using Python 3.12 (standard library for the generator):

```sh
uv run --no-sync python -B scripts/s18_bank.py prepared/s18-bank
uv run --no-sync python -B -m pytest -q tests/test_s18_bank*.py
```

Use a **fresh** destination. Existing banks are never overwritten. `manifest.json`
contains byte digests for six UTF-8 JSONL files, counts and audit diagnostics.
For a second build use another destination and compare all seven files. Keep the
confirmation digest fixed before model development. The split is logically held
out, not secret: the source can reconstruct it. No choosing models, prompts,
scorers or tokenizers on confirmation. If a label must change, version the bank.

| Split, per input language | Matched words | Changed question | Stable | Pairs |
|---|---:|---:|---:|---:|
| sanity | 20 | 20 | 0 | 40 |
| dev | 160 | 160 | 320 | 640 |
| confirm | 320 | 320 | 640 | 1,280 |

Five equal families in each split. Total 3,920 pairs, 7,840 distinct
(passage, question) inputs, 3,960 distinct passages, **500 grouped worlds**.
Two orders per world, with stable controls attached outside sanity. Both languages
share grouping IDs. Only polarity and role scenarios are direct semantic parallels;
lexical and combined tests are language-specific. Bootstrap entire groups, not
items. A distinct string is not an independent syntactic construction.

## What was generated

Eight Codex CLI 0.177.4 `gpt-6-luna` batches (four per language) proposed reusable
forms, not 7,840 independent completions. Each requested seven rows: location,
transfer, two part-of-speech words, two same-part-of-speech words, and combined
activity/location. Each row proposed two sentences and two questions. The extra
batch sought varied contexts after repeated wording in the first drafts. Raw
replies are not executable inputs: some lost placeholders, combined independent
clauses, repeated wording, or reversed the intended meaning. We selected and
edited clauses, repaired marker binding and agreement, clarified senses and
added inverse forms. The portable source of truth is `scripts/s18_frames.py`.
It contains three frame sets per language, one per split; vocabulary and some
subconstructions recur. Eight lexical forms: book/watch, bank/study, cocina/vino,
banco/vela. For future training reserve watch and bank, vino and vela from targeted
sense supervision, but include their individual uses in ordinary text. Enforce
those exclusions against the eventual training generator, not by assumption.

`scripts/s18_bank.py` uses seed 18042. Allocate unordered name pairs without
replacement before bilingual rendering. A colored object is not reused in another
location world, or in another transfer world; vocabulary may recur across tasks.
Keep permutations and controls together. Check raw names, room and object
identities when excluding these worlds from future training. No LLM supplies
the labels: language-specific frames map fixed roles to bilingual answer glosses.

## Controls and scoring boundary

- `bag`: identical questions, equal NFC case-folded word/punctuation multisets,
  distinct answers. Swap rooms, giver/recipient or actor bindings. Cross mention
  order, including the red cup in the study, explicitly not in the garage, and
  its three complementary forms. Both members must be right. Repeat multiset
  checks under the future reader tokenizer; character/subword boundaries matter.
- `broad`: hold the passage fixed and change only the question. In each location
  passage one object is located, one has only exclusions and one has conflicting
  evidence. A single location per object is assumed. Conflict can be two positive
  locations or affirmation and denial of the same location. The fixed mix controls global counts, but
  a solver might infer status by eliminating the other two. Do not treat this
  as a test of arbitrary status distributions. Counterbalance which person takes
  each sense, including within each development/confirmation word stratum.
- `stable`: reordering or voice changes under the same alternate question, or an
  equivalent question with an irrelevant window statement. Require both meanings
  correct, not merely agreeing. The latter control changes two surface features;
  do not interpret it as an isolated measure of distractor sensitivity.

Each row contains `items` and corresponding bilingual `targets` in the same
order. Give the reader **only** one item's `passage` and `question` with its
input language. Never input `answer`, `targets`, IDs, pair membership, order,
kind or family. Evaluate isolated prompts in shuffled order with no shared state.
Generate both languages from the same reasoning pass. Targets express meanings,
not exhaustive accepted wording. Freeze an independently calibrated rubric before
scoring. The tests verify quotas, uniqueness, role and location labels, crossed
order, participants and deterministic replay. They do not prove freedom from
all shortcuts. Blind AI sanity checks do not replace the planned human review.
