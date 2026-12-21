# 18Y — More situations, more wording, or more repetitions?

A new synthetic-only exploratory experiment. No human-validation claim, no
access to 18A confirmation or human QA, no new claim of general language
understanding. [18X](cognition-18x.md) motivated the design; its locked data
are not a new test. The user approved redesigning the task and one T4 for at
most 21,600 seconds, including setup, pilot, durable transfers and release.

## Design fixed before fitting

Use only the 478,857-parameter direct reader, same tokenizer, field supervision,
AdamW and language-specific initialization as 18X. Three starts 18001–18003,
Spanish initialization offset +100; no partner gradients. Frozen categorical
18B same-start cores and both decoders. First check 128 separate gold changed
pairs per task on the three cores with `s18y_data.pilot` and `s18b2_pilot.evaluate`.
Require 85% family macro and 75% per family, averaged over starts. Report any
weak individual starts. No scoring the reader panels for this decision.

|Readout|Situation pool|Frame triples per task|Updates|
|---|---|---:|---:|
|A0|small|7|5,000|
|A1|small|7|15,000, repeating A0 three times|
|A2|small|35|5,000|
|A3|expanded|7|5,000|
|A4|expanded|35|5,000|
|A5|expanded|35|15,000, continuing with more situations|

A0 and A4 are snapshots of A1 and A5, respectively. Four trajectories per
language/start, 24 fits, 36 readouts, 240,000 updates × 16 rows. A5−A4 is
**more data plus optimization**, not a pure duration effect. A1−A0 tests
repetition at fixed data. No early stopping or checkpoint choice from scores.

Each 5,000 updates contains 3,000 quartets per main task and 1,000 per
maintenance task, including status perturbations. Keep both changed members
and two wording/order variants together. A0/A2 and A3/A4 match semantic
tensors exactly within each pair. A0/A3 and A2/A4 match frame indices within
each pair. The 35 include all seven originals. Frame count is not a count of
independent syntax families. New wording also changes lexical and length
distributions. Core labels come from the program, not a language model.

The four-person lexical world uses two independent examples of each meaning;
only two people's senses swap. A new group is an unordered set of four names,
**not** a new sense, concept or necessarily a new target contrast. Activity
worlds retain two people, two rooms and signed evidence. Partition edges before
sampling. Reserve prior same-shape 18B, 18A, 18B2 pilot and 18X panel keys;
18X training is not an exclusion. Exclude each new pilot, dev and test world
from training. S requires five distinct small-pool witnesses per edge. Lexical
H contains three held names and one seen helper, so not all edges or queries
are novel; other H tasks withhold the tested edges. Only location and transfer
are aligned bilingual worlds, others are matched by block index.

Small pools: 730 per lexical task, 540 per activity, 3,000 each location and
transfer. Expanded pools: 5,000–9,000 per task, nested small prefix. At the
short budget only 3,000 distinct groups per task can be used. Location and
transfer therefore provide unchanged-data controls at 5k, not independent
tests of data expansion. Large decks cycle only after exhaustion. No new
concept vocabulary, no new consumer, no direct numerical comparison to 18X.

## Readout

One CPU pass per split (development, then locked), after verified release,
restoration and input checks. Primary: A4−A2 on both-member exact unordered
passage graphs for changed identical-bag UH (unfamiliar frame and held edge),
macro over the **three expanded families** (POS, same-POS sense, combined),
languages and starts. Also report the five-family macro, individual families,
per-start and per-language estimates and familiar FS regression. Use a paired
95% percentile interval with 2,000 world-index resamples within family, seed
18042, sharing draws across languages, seeds and models. Evidence of a useful
gain: ≥5 percentage points, lower bound >0, positive both languages and at
least two starts, no more than 3 points of FS regression on the same families.
Intervals condition on these frames and starts, not new authors or other seeds.

Secondary A3−A0, A2−A0, A4−A3, difference of differences, A1−A0, A5−A4
and A5−A1. Query and joint exact, frozen core and gold interventions, both
canonical decoder outputs from a shared predicted pass, broad and stable
controls. Report separately a crossed familiar / new modifier / reordered /
both diagnostic on the same worlds with fixed questions. It tests sensitivity
to an unseen adverb and a marked ordering, **not** acquisition of an unseen
content concept or a pure, unrestricted lexical versus syntax decomposition.
Do not pool the diagnostic rows as independent observations.

## Reproduction and gates

Start with the verified 18B v2 pack as described in [18B](cognition-18b.md).
From a new destination:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m scripts.s18y_prepare prepared/s18y
python -m pytest -q tests/test_s18*.py tests/test_train_s18*.py
```

Source frames are frozen; live authoring is not required. Three Luna 6 calls
(37,343 input, 27,520 cached, 971 output tokens) informed the additional
training language. AI authors supplied the annotated triples, an independent
AI author supplied held frames, and English and Spanish AI reviews informed
corrections. Match questions to their fact triple for transfer and activities
to avoid unintended changes of tense, manner or scope. Use a single invariant
location per activity session. Phrase-level shortcuts remain possible (desk,
articles and word order); disjoint full prompts and identical changed-pair
word bags do not rule them out. Some reordered diagnostics sound marked.

Actual expanded capacities: 9,000 each location, transfer and lexical task;
5,046 study and 5,050 cook. The long expanded stream has 204,987 distinct
normalized English prompts and 204,977 Spanish. All diagnostic unseen types
were exactly the five reserved adverbs per language. Fixed training widths
134/30; 5,876,686,848 counted FLOPs/update. Gold pilot macro 93.26%, lowest
family transfer 86.72%; start 18002 transfer only 90/128. No seed selection.

Use `PYTHONPATH=.:src:scripts python scripts/train_s18y.py` with the 18X
plan/ack interface, study s18y, zero base generation, `prepared.pt` from
stream.pt, empty parent dictionary. T4 deterministic FP32 math attention,
AdamW 0.0006, norm clip 1, no resume or tier changes. CPU int16 memory map,
per-stream staged batches. Verify immutable source/stream and storage before
allocation. Require dummy replay, a durable pilot, and 1.35 × projected time
plus 2,300 seconds remaining. Save all states every 2,500 steps including
stopped trajectories. Retain latest two durable generations and verify release
and terminal restore. `s18y_report.read_split` accepts CPU state dictionaries
and the per-tensor 18B pins from the pilot. Never substitute a partial cohort.
