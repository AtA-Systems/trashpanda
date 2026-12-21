# 18X · Exploratory synthetic-only encoder replacement

Separate from [18B2](cognition-18b2.md). The human-reviewed experiment is
paused, not reclassified. This user-approved synthetic-only run has **no human
validation or qualification status**. Do not open 18A confirmation or use
public QA. No new model selection from the locked split. No subsequent stage
is authorized here.

## Freeze before training

Use the 18B2 four-cell architecture × diversity contrast, fixed categorical
partners, start IDs and pilot exclusion keys. The independent CPU eligibility
pilot passed; pre-register all four cells and the original frozen encoder as a
descriptive reference. English starts 18001–18003; initialize Spanish at
start+100. Same initialization for common parameters within language/start.
24 isolated fits, no partner, answer or test data on the training path. A has
478,857 trainable parameters, B 467,411. Shared 96-wide backbone; the predicate
link doubles as the anchor; binary token starts rather than full span ends.
A predicts fields directly, B can only mix predicted token concepts and NULL or
implicit polarity through predicted links. `s18b2_model.loss` averages start BCE
and eight role labels per content token; field and link losses use the 18B field
mask, unit/link/field weights 0.5/0.5/1, equal passage/query. No contrastive loss.

Reproduce from the parent grounded-v2 pack (see [18B](cognition-18b.md)):

```sh
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
python -m scripts.s18x_prepare prepared/s18x/frozen
python -m pytest -q tests/test_s18*.py tests/test_train_s18*.py
```

Use fresh destinations. Source of truth is the annotated training and held
frame banks plus `s18x_reviewed.py`, not live API calls. Two ephemeral Luna 6
calls proposed training language (26,992 input tokens including 19,200 cached,
645 output). AI authors adapted the training frames and separate AI authors
wrote held frames. Two independent AI audits of the frame banks informed fixes
to location vs visibility, activity vs intent, contradictory exclusives and
lexical ambiguity. Two further AI reviewers inspected the corrected renderer and
182 normalized training prompts each in their respective languages. All sentences
refer to one snapshot or one upcoming session, not arbitrary temporal reasoning.
Only the programmatic resolver assigns targets. No evaluation prompts or checkpoint
predictions were used to tune training. Train and held renderers are never part
of the worker archive.

Use allocation seed namespace 18202. Each language has 20,000 quartets, 3,000
per main family and 1,000 per maintenance family; repeated scenarios are not
independent. S edges have ≥5 distinct training witnesses, H are excluded from
that task, including location maintenance, and lexical maintenance uses other
forms. Keep three-person sense scenarios. Same facts, query and answer in
both streams by construction, checked before training. Two narrow variants or
six rotating families. The four non-location maintenance tasks use fixed frames
and can include repeated exposures. One-hot checks are exhaustive sparse gather
plus sampled dense routing. No held-out text in training; identical normalized
passage/question collisions fail preparation. Serialize CPU hashes in audit.json.

**Differences from the human design:** U indicates independently authored frame
banks, not guaranteed disjoint syntax or familiar words. Some component phrases
recur; lexical coverage and BPE lengths differ. Count novel normalized types
per stream in audit.json. Do not attribute a diversity effect to syntax alone.
No human or withheld-lexeme transfer claim. Each world has F/U × bag/broad/stable
pairs sharing a base; resample worlds, not rows. Broad changes switch the query
except location (alter evidence for the queried object); stable reverses facts.
32 worlds per family and edge stratum per language/split, 1,920 pairs including
controls. Closed-set exact targets only. No calibrated meaning scorer. No
unrestricted language, inference-about-writers or MS4 claim.

## Budget and readout contract

Train with `PYTHONPATH=.:src:scripts python scripts/train_s18x.py` using the
`run_s16b.setup` plan/ack interface (study s18x, prepared.pt = stream.pt, empty
parent dictionary). T4, Torch 2.14.1+cu130, deterministic FP32 math attention.
5,000 × 16 per fit, fixed 112/32 training widths, AdamW 0.0006 defaults,
foreach off, norm cap 1. CPU counted costs A 5,133,156,352 and B 5,113,339,904
per update. Preserve A at 4,980 and B at 5,000 as work-matched; equal exposure
5,000 primary. One 14,400-second allocation including release, no automatic
resume or upgrade. Require durable dummy pilot and 1.35 × projected compute
plus 2,000 s remaining. Check losses/cursors every 100; durable all-fit saves
every 1,000 with two latest generations retained. No panel monitoring.

After verified release, restore the terminal and matched weights, verifying all
optimizer cursors, pins and frozen partners. One CPU readout per split, dev then
locked; no reselection. Primary B2 − A2 UH changed-bag passage graph exact on
**both members**, ignoring fact order but not multiplicity. Average equally
across families, languages and starts. Apply the structural-effect decision from
18B2 (≥5 pp, paired bootstrap lower >0, positive both languages and ≥2 starts,
FS regression ≤3 pp). Use 2,000 whole-block resamples within family, seed 18042.
Report per-language and per-start estimates, frame sensitivity and secondary
factorial contrasts. Secondary query/joint exact, hard passage, gold interventions,
core codes, both decoders from one predicted pass, exact generated canonical
strings per route and both-correct; never credit blank/malformed outputs.
Treat bootstrap intervals as conditional on this design; synthetic simulation
indicates only ~42–50% chance to clear both primary numerical criteria at a
true 5 pp effect under the sampled assumptions. Do not widen a failed test.
