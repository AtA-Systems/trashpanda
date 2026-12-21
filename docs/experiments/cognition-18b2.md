# 18B2 · Does explicit semantic composition improve a replaceable reader?

**Design only.** No synthesis, human collection, allocation, training or scoring
is authorized by this document. This is a new stage, not a retry of [18B](cognition-18b.md).
The [series rules](cognition-18.md) apply unless explicitly narrowed here.

## Decision and scope

18B changed wording and worlds together. On changed development pairs its
categorical reader achieved 16.46% exact; intervening on facts alone gave 80.83%
core-code exact, and intervening on facts and query gave 99.58%. Gold fields
already encode roles, polarity and resolved glosses. This is a reason to isolate
extraction, **not** evidence for general reasoning or a guarantee of transfer.

Test whether forcing a learned path through mentions and their bindings improves
**passage extraction on new wording and new combinations**, controlling for
supervision and training diversity. Distinguish a relative effect from a useful
upgrade. No change to concept inventory, tokenizer, wire, reasoning task or
language count. No training through a partner, selection of partners, new text
baseline or architecture-superiority claim. No chains, discourse, unseen concept
IDs, nested negation or general word-sense claim. An activity in a room is not
an extra sense label. Do not force 'where I usually study' into this ontology.

## Four cells, paired by start

| Cell | Path to records | Training surfaces per meaning pattern |
|---|---|---|
| A1 | direct | narrow |
| A2 | direct | diverse |
| B1 | composed | narrow |
| B2 | composed | diverse |

Three starts 18001–18003 × two independently initialized language encoders ×
four cells = 24 fits. Pair each with **its own start's** unmodified categorical
18B core and both decoders (grounded-v2 generation 22; require verified 18B
receipt and per-tensor hashes before and after). Freeze training manifest
`64c03a047c1889523dd9b0b1261ef26aafab76421e745dbe02f6036ec85311d8`,
118 ordered IDs, tokenizer, 160-token ceiling including markers, seven facts plus
reserved query and four-unit answer bound. Run original encoders on the same new
panels as a descriptive reference only. A1 is a new supervision-matched control,
not a historical replay. English and Spanish see parallel schedules.

Only **location and transfer** use identical canonical worlds, query graphs and
edits across EN/ES. Verify this before rendering, ignoring fact order. Compute
cross-input graph agreement and the ≤10 pp UH input gap only there: for each
output language compare EN vs ES paired correctness macro-averaged over those
two families and starts. POS, same-POS and combined activity (study vs cook)
are block-matched for sampling only. Report each input language separately;
never score those graphs against each other. All five families still contribute
to each route's own thresholds.

### Mechanism, not just more annotations

Each encoder separately reads raw passage and raw question. Shared within a
language: width-96 two-block Transformer backbone, contextual token vectors,
learned event prompts, mention and relation heads. No gold segmentation, sense
tag, template, question-conditioned passage, parser, dictionary, oracle ordering
or rule repair at inference. Auxiliary labels come from audited render provenance:

1. Per token predict a span boundary and start concept(s) over the fixed units.
   Anchor a multi-token mention at the first subword. Include predicate, name,
   object, attribute, room, gloss and explicit negation cues. Allow more than one
   unit per anchor (e.g. a sense predicate and its gloss). Keep token offsets
   through normalization; do not infer alignments from question answers.
2. Each learned event prompt predicts an anchor and for each field a distribution
   over mention starts plus NULL and implicit positive polarity. Supervise links
   to the correct mentions, not just the set of concepts. Reused mentions may
   have multiple incoming links. A repeated entity must bind to the occurrence
   in its clause. Annotate omitted subjects only when the antecedent is unique.
   For a question, label a query record, never its answer. Anchor the query
   predicate at the interrogative or content head specified by the annotation
   guide, comparisons at the expressed comparative (never infer an inverse fact),
   clue/context predicates at the clue/day head, and implicit sense predicates
   at the target mention. Mark implicit predicate uses as such. No unlicensed
   pro-drop. For shared verbs with multiple complements, order records by
   predicate offset then complement offset then participant offset; require
   unique ordering or reject. Counterbalance evidence order. Absent prompts
   predict blank. No slot index hints from the generator.
3. **A:** direct field classifier from the contextual event/role readouts;
   mention/link predictions are auxiliary only. **B:** each role reads a weighted
   mixture of predicted role-specific token concept distributions using its
   predicted links. Mask padding and BOS/EOS, multiply token weights by the
   predicted mention-start probability before renormalizing with the NULL/sign
   alternatives, and penalize mass on non-starts through the link loss in both
   cells. NULL maps to blank. In both cells mask the implicit positive option
   **before softmax** for every non-polarity field and every query. Only a fact's
   polarity link may use that option, which maps to `+`.
   No residual hidden-vector or text-to-field bypass. Train with differentiable
   mixtures and field NLL, no gold links fed forward. Both emit hard argmax IDs
   through the same canonical mask and categorical codec. Inspect soft routing
   by additionally hardening links at evaluation and masking non-predicted
   starts (threshold 0.5); report off-span mass and any collapse as shortcut
   risks. Contextual token states can still carry global information. Common
   heads, labels and loss weights; do not count B as a
   hand-coded grammar. The contrast is the full routing constraint, not proof
   of a unique cognitive algorithm.

Freeze exact head shapes on dummy batches. Keep trainable parameters within 5%
per language, no dead padding parameters; tune only readout bottleneck width on
shapes before training, not accuracy. Unit, link and field losses separately mean
normalized over eligible cells, weights 0.5/0.5/1.0; equal passage and query
weight. Use the 18B field mask; include NULL links for empty roles on real events.
Use all non-padding content tokens. Both cells use identical role-specific
concept heads, anchor, span and link targets, masks, and loss denominators.
Before any fit, replace learned distributions with one-hot gold distributions:
the B path must reproduce **100%** of every field, including blanks, for all
facts and queries across all training and evaluation patterns. Custodians run
this static check on sealed data; disclose only pass/fail. On failure revise the
annotation contract symmetrically before freezing, never add a B-only fallback.
Test no-gradient and no-forward-bypass contracts, misbinding interventions,
blank masks, graph round trips and raw-text-only replay before the pilot.

## Cross the two distribution shifts

Create a **new** programmatic world/realization bank, not the 18A test. Before
rendering, allocate independent pools for training, development and locked test.
Group by full underlying scenario including distractors, ignoring order, language,
role reversal and associated edits. No exact world crosses pools, even if its
local combinations are familiar. In each evaluation pool render each sampled
world twice: familiar surface F and withheld surface U. Cross with separate
matched worlds whose designated local combination is seen S or withheld H:

| Panel | Surface | Local combination |
|---|---|---|
| FS | training frame | seen |
| US | new frame family | seen |
| FH | training frame | withheld |
| UH | new frame family | withheld |

A frame family is a normalized construction with placeholders, grouped with
punctuation, trivial synonym and inflection variants. F uses only the common
narrow bank. U-dev and U-test share no construction families with training or
each other. Require training coverage of every content word in the controlled
panels in its language; unknown function words and BPE length distributions
reported separately. Keep the BPE fixed. This controls concept inventory, not an
assumption that matching BPE IDs makes lexicons equivalent. Balance S/H on atom
frequencies, number of events, answer type, foil type, order, polarity and
length bins. Stratify by language and report residual imbalance.

Use five equally weighted families. Withhold **local edges**, not word types:

| Family | Held combination, closed under paired edits | Required contrast |
|---|---|---|
| Location | colored object × room, both candidate rooms | supported vs excluded location |
| Transfer | unordered person pair × item | reverse giver/recipient |
| Part of speech | person × ambiguous form for both participants | verb vs noun use |
| Same part of speech | person × ambiguous form for both participants | contextual sense |
| Combined | person × activity-location, both people/rooms | bind person, activity and polarity |

Build balanced disjoint edge lists with a deterministic constrained allocator
(seed 18202), then sample distinct complete worlds around them. Require S edges
in at least five distinct training worlds, H zero in **all** training tasks,
including maintenance contexts, distractors and queries; each atom in ≥20
training worlds. Dev-H and test-H edges are disjoint. S edges may recur between
pools, never the same complete world. An atom for this audit is a semantic
unit, not a placeholder or a byte. For ambiguous forms use multiple cue contexts
and vary partners; an edge covers both glosses. Specifically:

- English POS = *book* (reserve/publication); same-POS = *study* (private
  office/research, **both nouns**). Spanish POS = *cocina* (prepares food/kitchen);
  same-POS = *banco* (bench/financial institution). These are the grounded-v2
  `SENSES` entries. One word per stratum cannot support a claim about new words.
- Per form assign 8 names dev-H, 8 different names test-H, 18 S. Rotate sets
  across forms; train all names in other roles. Use three people **in all
  lexical cells including training**, each with one occurrence of the same form.
  Swap the two contrasting bindings; keep a third occurrence fixed as a foil.
  Balance its sense, target sense, target position and participant frequencies.
  Allocate disjoint unordered triples, reserving all permutations, edits and
  questions together. Each H pool offers C(8,3)=56 triples for 32 worlds;
  S has C(18,3)=816 for 64 evaluation worlds plus training. The third fact
  also distinguishes these graphs from 18B's two-person lexical scenarios.
  Charge this additional load equally and test the frozen-core ceiling separately.
  Check per-person/word-only shortcuts: H isolates recombination, not unseen
  names, and cannot be atom-identical to S within a single form. For lexical
  S/H balance, minimize name-frequency differences **in aggregate across
  rotated forms**; report residuals per split, form and language. Within each
  form balance counts among eligible participants, not across disjoint sets.
- For transfer use two different colored items and opposite directions between
  the same two participants; close both item edges, reverse directions together,
  and vary the second item so a familiar local edge does not identify a world.
  Location uses a second, independently varied colored object with its own
  assertions; vary the foil so each S link occurs in ≥5 distinct worlds even
  with only a few trained rooms per item. Use the same foil policy for S and H;
  hold all tested edges together, never answer by unique item or clause position.
- For other families solve the same capacity problem with explicit edge lists
  and world reservations, not independent sampling with replacement. For
  combined changes reserve all four person × activity × room links; partition
  the eight rooms into two dev-H, two test-H and four S **per person**, rotating
  assignments across groups of people so every room is trained and pairs share
  eligible rooms. Verify counts after excluding old scenarios. Upper bounds
  are not proof of feasibility. Require a zero-collision allocation certificate
  and a balance table before surface generation. Repeated training quartets
  are allowed, but never count repeats as distinct support.

Keep watch, bank, vino and vela out of targeted training; report their contextual transfer
as a separate exploratory slice, not part of the factorial. Record existing 18B
exposure by edge and by whole graph in a separate ledger: H means new to the
**replacement encoder**, not necessarily the frozen consumer. Reject exact 18B
training scenarios on evaluation and keep prior 18A development regression-only.
Never read confirmation to build or select anything. Pin collision checks via
pre-existing reservation keys; abort on infeasibility, do not relax after scores.

### Material and sampling

- Prepare 5,000 batches × 16 per language: four groups of four exposures each.
  Group = base, meaning-preserving variant, changed binding/polarity, and its
  meaning-preserving variant. Narrow uses the same frame family with clause
  reorder or a second equivalent realization; diverse rotates across families.
  Every batch schedule, group, query and canonical graph multiset is shared
  across cells. No contrastive loss in this factorial. Count repeated exposures,
  not 80,000 independent worlds. Across every 20 groups: three per main family,
  plus five maintenance groups (comparison, action/reason, clue, context,
  missing/conflict). Preserve direct/inverse comparisons and grounded clue
  supervision. No clean or noisy core training. No evaluation rows as examples.
- Narrow: one common construction family with two realizations per task pattern.
  Diverse: common plus five additional families, balanced rotation, not extra
  examples. Match per-concept and answer exposures exactly. Document word counts,
  syntax signatures, BPE lengths and any lexical differences. Pin four U families
  per task pattern in each evaluation pool and language. Separate passage and
  question frame assignments. Include active/passive, order and negation scope
  variation where meaningful. Never let a frame alone determine the correct side.
- Author training surfaces as reusable bilingual templates with annotated slots;
  Luna may propose **training** frames only after separate approval. Humans or
  independent authors create held constructions without seeing model outputs.
  Programmatic graphs and evidence resolver supply gold. Two fluent reviewers
  per language check every frame and 150 stratified rendered groups per language
  (90 train, 30 dev, 30 test; cover every task and change kind). This is 20,000
  parallel training groups, not 40,000 independent worlds. Automate exhaustive
  placeholder, agreement, alignment, resolver and collision checks. Expand any
  failed audit to its whole template family, resolve disputes before sealing.
  Reject ambiguity, bad agreement, changed
  scope or nonunique alignment; log all exclusions. No public QA, pilot, or
  independent certification examples. No synthetic substitutes for human review.
- For each of dev and test, per language × family × S/H sample 32 distinct
  worlds; render each at F and U with a changed same-word pair, a broader
  question/evidence change and a stable control. That is 320 worlds and 1,920
  pairs per language per split, 32 pairs/family/panel/kind. Counterbalance
  positions, names, affirmative order and query targets; verify normalized AND
  post-BPE unordered counts for changed bag passages with identical questions.
  Reuse `s18b_prepare.source` (case-folded word/punctuation normalization) and
  uniform ByteLevel prefix spaces. Require 100% post-tokenization parity; report
  failed candidates and causes rather than selectively dropping hard pairs.
  Include supported, negative-only, positive/negative contradiction and competing
  positives on location broad changes; balance status and distinguish false
  refusals from unsupported claims. For the primary extraction score use only
  the changed bag pairs. Report all three pair kinds separately.
- Independently written transfer diagnostic: 40 new situations per language,
  eight per family, at least four fluent writers per language blind to templates,
  one changed pair each. Keep raw submissions, unsupported and rejected items in
  the denominator. No writer overlap with frame authors. Not 18E certification.

## Measurement and decisions

**Primary outcome:** on UH changed bag pairs, both predicted passage graphs
exactly correct, all fields, signs and multiplicities, ignoring only record order.
Do not use question information. Compute per family, input language and start,
then equal-weight macro means. **One primary contrast:** B2 − A2. Declare a
useful structural effect only if ≥5 percentage points, paired 95% lower bound
above zero, positive in both languages and at least two of three starts, and ≤3
points FS regression vs A2. Otherwise report no demonstrated useful effect,
not equivalence. Secondary descriptive estimates A2−A1, B1−A1, B2−B1 and
(B2−B1)−(A2−A1); distinguish an interaction from an additive gain. Report
FS→US and FS→FH drops within each cell, plus UH and individual-start ranges.

Resample 2,000 times (seed 18042) by matched S/H world block within family,
retaining realizations, routes, languages, starts and all cells together. Align
language-specific word tasks by sampling block, not by claiming translation
equivalence. Report percentile intervals conditional on these writers, frames
and starts, plus leave-one-frame-family-out sensitivity. Do not treat two
answer languages as independent replications. At 32 worlds/family small effects
may remain unresolved; never increase the sample on seeing scores. For example,
with 160 independent blocks and 25% paired discordance, a 5 pp binary difference
has approximate SE 3.9 pp before language/start averaging. The 5 pp threshold
is a minimum effect of interest, not a powered guarantee. Report the continuous
estimate and interval even when inconclusive. Simulate power with plausible
block and frame correlations before freeze; any resize requires fresh review.

Secondary: token span/concept F1, labeled link F1, exact query, scoped polarity,
word meaning, partial field F1, hard-link sensitivity, fraction of distinct valid
answers, exact code pairs, both generated texts correct, each route and start,
missing/conflict separately, stable both-correct, cross-language graph agreement
**and** both-correct on aligned worlds. Report first/last mention, question-only
and unordered identical-input ceilings on changed bags. Diagnose gold-facts-only,
gold-query-only and both-gold interventions with the same frozen consumer;
never substitute them for actual reader results. Compare the original 18B
encoder and report the clean-core ceiling on every slice. Exact strings are not
human-validated meanings. Use parent scoring calibration or blind human grading.

Relative improvements are not reader qualification. On development nominate
at most one cell clearing ≥85% **joint** UH paired exact passage-and-query
records per input language (also report both marginals and joint errors; do not
multiply marginals), and the parent 18A changed-pair, family, broad, aligned-gap
and per-start floors on UH. Require ≤3 pp FS generated-pair regression per route
vs A2. The original 18B comparison is descriptive, not a retention gate: its
training surfaces differ. Report changes on a separate unchanged 18B familiar
sample as an explicit check for forgetting. Break ties by lower
counted work then parameters then cell ID. Precommit all four cells to one
locked factorial readout regardless of nomination; no reselection. Only a
pre-nominated cell clearing the same locked gates can qualify. No automatic
advance. Human diagnostic remains descriptive. Preserve 18A confirmation sealed.

## Resource and freeze gates

Provisional additional ceiling **four T4-hours**, not carried over or authorized.
One T4, one dummy timing/optimizer replay pilot, no tier upgrade. AdamW 0.0006,
default other settings, clip 1 per encoder, FP32 deterministic math attention,
5,000 updates, no early stopping. Common padded shapes per language and batch
across cells. Primary equal exposure; retain secondary matched-work snapshots
at floor(minimum total counted work / cell work per update) using frozen CPU
operator counts and fixed padding. Include auxiliary heads in update costs.
GPU limit covers new fitting, pilot, transfers, checkpointing and release only;
report historical partner cost separately. Run all decoding, hard-link reruns,
interventions and matched-work evaluations on CPU. Benchmark complete batched
CPU scoring on dummy inputs before launch. Time warm and steady-state dummy
updates for both architectures and languages and a representative verified save;
require 1.35 × projected runtime for all 120,000 fit updates plus setup, saves
and release reserve to fit. Budget authoring, review and CPU time separately.
If the full schedule,
verified transfers and release margin cannot fit, stop and revise before fitting.

First prototype the CPU allocator, one-hot round trips and tokenizer checks on
fixtures only. Before paid fitting, run the frozen core on pilot-only gold graphs
(including three-person lexical graphs); require ≥85% macro and ≥75% in each
family on changed pairs or revisit scope. Do not optimize on locked worlds.
Before approval to execute: freeze actual frame/edge manifests, coverage and
leakage reports, annotation guide and alignment tests, scoring rubric, provenance,
review receipts, compute and parameter tables, seeds, code commit, parent tensor
hashes and recovery rehearsal. Keep two durable generations and original deadline
through confirmed release. Publish no checkpoint or raw review. This protocol
specifies a design; it is not an implementation or a result.

Inspiration: [COGS](https://arxiv.org/abs/2010.05465),
[CFQ / DBCA](https://arxiv.org/abs/1912.09713),
[structural parsing](https://aclanthology.org/2023.emnlp-main.69/),
[intermediate representations](https://arxiv.org/abs/2104.07478),
[HANS](https://arxiv.org/abs/1902.01007). These motivate choices, not expected scores.

## CPU pilot freeze (before reading partner predictions)

This stage is an eligibility screen only, not the four-cell comparison. Run
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m scripts.s18b2_power`,
`python -m scripts.s18b2_parity` and `python -m pytest -q tests/test_s18b2*.py`
from the project root with `src` on the import path. The power calculation
uses simulated differences, not study outcomes. The routing checks use synthetic
one-hot fixtures; the BPE checks use ten illustrative pilot-only pairs. Neither
is a substitute for checking the reviewed materials.

Call `scripts.s18b2_pilot.inputs(pack)` on the verified 18B grounded-v2 pack.
Generate 128 changed pairs per task with seed namespace `18202:pilot:<task>`,
excluding prior same-shape scenarios via training tensors and prior reservation
keys. Reserve these pilot keys from all subsequent splits. Location uses two
objects with opposite supported rooms and compatible negatives, transfer two
opposite handovers, lexical tasks two swapped people plus a fixed third person
whose sense is balanced, and study/cook two opposite activity locations. Shuffle
fact order, keep queries fixed. Each side has one answer unit plus EOS. Exactly
1,024 distinct pilot pairs: count the two common tasks once, not once per route.
The abstract allocation witness checks edge capacity only, not maintenance
leakage, full schedule balance, surface coverage or human signoff.

Use `scripts.s18b2_pilot.evaluate(pack, data, fetch)` once, with `fetch(seed)`
returning the verified terminal categorical system state dictionary, no fitting,
no text decoding. CPU deterministic FP32, one thread, math attention, no fast
path. Require both members' canonical core codes exact. Mean over starts and
within-family tasks (English/Spanish POS, noun senses and activity pairs), then
macro-average five families. Report each start and task. Stop if macro <85% or
any family <75%. No alternate seeds, panel reselection or compensating changes.
Pin the input receipt before inference: SHA-256
`11fad7c572aa7a171604467ff25e66b4d39da3e62442c3c18cebeb52496caced` (sorted
JSON metadata from `inputs` plus `parent` review and `manifest` SHA-256 values).
