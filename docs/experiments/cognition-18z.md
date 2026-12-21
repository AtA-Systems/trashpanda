# 18Z — How far do width, depth and training time take the same reader?

**Execution amendment after the [T4 benchmark](../../reports/cognition/18z-t4-benchmark.md):**
One user-authorized Tesla T4, maximum 28,800 seconds including the integrated
pilot and release. No relaunch, extension, tier change or other allocation.
Stop before training if the timing gate fails. Earlier design: `81c91c4`.
Synthetic English/Spanish study following [18Y](cognition-18y.md). No human
validation, MS4 certification, or scoring of 18A confirmation. No 18Y score is
fresh evidence. No added concepts, pretraining, joint gradients or larger core.

## Question and experimental unit

Does either larger encoder improve extraction at its own validation-selected
stop? At approximately 2M parameters, does a deeper, narrower encoder outperform
a wider, shallower one? Compare learning speed separately at equal examples
and equal counted work. These are comparisons of trained recipes, not proof of
a capacity ceiling, a pure effect of depth, or mathematical convergence.

|ID|Width|Encoder blocks|Trainable parameters per language|
|---|---:|---:|---:|
|S|96|2|478,857|
|W|224|2|1,976,073|
|D|184|4|1,948,337|

D has 1.40% fewer parameters than W. All have four attention heads, 2× GELU
feed-forward width, no dropout and **one additional** cross-attention reader.
Vary all width-dependent projections, embeddings and heads, including the
pointer divisor `sqrt(width)`. Keep the 18Y direct field head and auxiliary
losses. No gold inputs at inference. Match S to `s18b2_model.Encoder(False, …)`
including initialization, logits, gradients and one update on CPU fixtures.
Use deterministic FP32, math attention, AdamW (betas .9/.999, eps 1e-8,
weight decay .01, foreach off), clip global norm at 1, batch 16. No change
of precision or batching between arms. Three starts 18001–18003, Spanish
+100. Pair start indices and data, not claims of identical initial weights.

Run **18 independent fits**, three shapes × two languages × three starts.
All 18 advance concurrently using independent CUDA graphs and streams.
One update per active fit per tick; independent optimizer, device LR scalar,
validation, selection and stop per fit. Each tick stages two batches from
resident int16 tensors. No shared gradients, votes or extra updates for
survivors. Remove stopped fit graphs; no graph shape change needed. Rate
search likewise uses 18 independent graphs (three rates instead of starts).
Same-start frozen 18B generation-22 categorical core and both decoders only
after training. No 5M arm. Any hardware pilot is disposable and fit-free.

## Data and information barriers

Use the 35-frame A4 generator (`b932d55`), 15,000 ordered batches per
language, 240,000 rows. The old generator exhausts eligible activity worlds:
**do not reuse the exact 18Y deck**. Before any fitting, reserve separate
monitor-only held edges first (below), then reserve 128 supported
worlds per task from the old large training deck, scanning backwards, accepting
only if removing the world leaves ≥5 distinct witnesses for each of its edges.
Shuffle these reservations with `Random('18z:S:'+task)` and split 32/32/64.
Remove every occurrence from the training source, including maintenance;
cycle the remaining ordered deck to the old number of draws. Use the same
new stream in every arm. No reshuffling, augmentation or test-derived changes.
Pin tensors and export training-only inputs. At 15k restart from batch 1;
30k measures a second pass, not twice as much independent language. S worlds
are new to these fits, not the historical 18Y readers. Train from scratch;
18Y weights and panels never choose rates or checkpoints.

Run `python -m scripts.s18z_capacity` with the 18B v2 parent. Exclude earlier
same-shape worlds and panels as in 18Y plus 18Y pilot and panels. For activity
monitor H choose two previously supported rooms across 12 seeded names with
≥32 eligible person pairs, minimizing discarded training groups. Remove all
training worlds touching those held edges. Keep the original fully unseen
edges for locked H. For ambiguity partition the eight unseen names into four
per split. For location/transfer use separate held pools. Require disjoint
held edges between monitor and lock and no shared evaluation world.

|Abstract CPU inventory|Training groups|Supported reserved|Monitor H available / need|Locked H available / need|
|---|---:|---:|---:|---:|
|Location|8,872|128|5,239 / 32|5,238 / 64|
|Transfer|8,872|128|15,639 / 32|15,638 / 64|
|Each lexical form|8,872|128|1,950 / 32|1,950 / 64|
|Study activity|2,971|128|53 / 32|77 / 64|
|Cook activity|3,011|128|54 / 32|67 / 64|

The table is per **task**, not additive within a language. Each language
has exactly one task per family and exactly five full quotas. In family order:

|Family|English task|Spanish task|
|---|---|---|
|Location|at|at|
|Transfer|give|give|
|Part of speech|book|cocina|
|Same-POS sense|study-noun|banco|
|Combined activity|study|cook|

Each task uses 32 rate S, 32 monitor S, 32 monitor H, 64 locked S and 64
locked H worlds. Location and transfer reuse the same underlying groups across
languages. Per language, rate and monitor contribute 5 × 32 × 2 = 320 and
5 × 64 × 2 = 640 pairs. Locked contributes 5 × 128 × 2 × 3 = 3,840 main
pairs, 320 of which are primary UH changed-bag pairs. Diagnostics are extra.

This explicitly trades activity variety for clean held-edge monitoring, so
even S is **not** an 18Y replication. Each activity group appears about three
times on average in the first pass alone. Cook has only three spare H worlds;
if rendering loses more, halt and amend before tuning, never weaken the gate. These abstract counts alone are not
clearance: the full rendered audit below is a hard gate.

Construct disjoint **rate**, **monitor** and **locked** world and wording
pools before tuning. Use only metadata for excluding prior worlds. Require
canonical world (order, swaps and query collapsed), normalized prompt and
BPE collision audits against training, pilots and earlier evaluation panels.
Reserve identical semantic blocks across architectures and starts; align
EN/ES location and transfer exactly, other families by matched block ID only.
All five 18Y families, same four-person ambiguity task, signed activity,
location and opposing transfers. Use programmatic graphs, changed identical
word and BPE bags with fixed questions, foil and order balancing. Check
bindings, oracle routing, temporal/polarity consistency and answer reversals.
Independent AI authors per split, blind AI review in each language and a
second pass on flagged material. No human datasets. Hash frames, assignments,
samples, role labels and token inventories before any model predictions.

- Rate and monitor each: 32 supported worlds/family/language (≥5 distinct
  training witnesses per edge). Monitor also has 32 target-held worlds per
  family. Render familiar and split-specific unfamiliar wording, eight new
  triples per task/language/split. Rate: 320 pairs; monitor: 640 pairs per
  language per fit. Select only on unfamiliar frames: US for rate, equal
  US/UH for monitor. FS/FH are retention diagnostics, not stopping votes.
- Locked: 64 supported and 64 target-held worlds per family/language. Render
  every world in familiar and unfamiliar language (FS, US, FH, UH). Use 16
  independent held triples/task/language, four blocks each per stratum. Add
  broad changes and stable reordered pairs separately; never treat them as
  independent repeats. Keep transfer manner and activity time consistent.
- Target-held means **both contrasted targets** use unseen task edges in 18Z;
  foils may be familiar. For lexical tasks use two held names and two supported
  foils, always query one of the two held people. For activities both contrasted
  people must lack both room edges. For transfer hold both person-pair × item
  edges, for location both item × room cross-products. Check actual incidence
  including maintenance rows. Enumerate capacity before accepting the design;
  no silent reuse, downsizing or relabeling. Report differences vs 18Y H.
- On the same locked worlds cross known versus withheld modifiers with familiar
  versus reordered clauses, fixed questions. Also stratify natural held frames
  by training word coverage. Modifier robustness is not new-concept learning.
  Check article, desk, person position and negation shortcuts. Include positive
  plus compatible negative, negative-only, contradictory and role-reversal cases.

## Equal tuning opportunity and stopping

One disposable start 18901 (+100 ES), both languages, each architecture at
peak LR {0.0001, 0.0003, 0.0006}. Run 5,000 updates per candidate, linear
warmup from peak/500 to peak over steps 1–500, then flat. Use the same 18Z
prefix. Rank per architecture by mean US paired passage exact across
languages, families and checks 3k/4k/5k; break ties by lower US field NLL then
lower LR. Choose one rate per shape, discard pilot states, freeze choices
before main fits. Nonfinite candidates fail and remain recorded. No extra
search for an apparent loser. A rate is eligible only if both languages finish
with finite results; no eligible rate for any shape halts the study. This fixes
opportunity, not optimal learning rate.

Main fits use that warmup. Every 1,000 updates, in eval mode without gradients,
measure monitor paired unordered passage graph exact on **both** members,
macro by task and US/UH stratum. Record joint graph+query exact,
masked field NLL, total validation and training losses, gradient and clipping
statistics. Never use locked outcomes, decoder scores or another fit to stop.

1. From 15k onward retain the single checkpoint with best raw monitor
   US/UH score, ties by lower US/UH field NLL then earlier step. No weight
   averaging. Separately use the trailing three-check mean (13k–15k first)
   for all patience comparisons. Report the selected and terminal scores.
2. Patience is separate from best selection. Initialize the reference at 15k.
   Reset stale count and reference only on ≥1.5 percentage point cumulative
   improvement of that smoothed mean over the reference. After five stale checks halve LR for the
   next update, reset stale count without lowering the reference. Allow two
   halvings. After five more stale checks stop independently (earliest 30k).
   Further genuine improvements reset patience, not the halving count.
3. At 60k (four passes) stop regardless; plateau takes precedence on ties.
   Report `plateau`, `step-censored` or `failed` per fit; never call the cap
   convergence. Quarantine a fit with nonfinite loss, parameters or gradients;
   finish healthy members only within the same cap. Stop on shared corruption.
   No seed replacement or incomplete primary
   comparison. Preserve selected **and** stopping checkpoints, with cursors.

## Analysis lock

Primary: both-member unordered exact passage multiset on UH, equal average
over five families, languages and starts at selected weights. Missing/extra
facts and duplicate multiplicity count. Three prespecified contrasts W−S,
D−S and D−W, no post-hoc winner vs baseline. Assign each held triple to a
fixed group of four matched world indices in both languages. Resample 16
whole triple groups with replacement within each family 10,000 times (seed
18042), preserving all arms, starts and languages. Report paired two-sided
98.33% percentile intervals (Bonferroni family of three). Conditional on these
authors and starts; show seed and language effects, leave-one-triple-out and
leave-one-family-out results. Three starts and 16 wording groups per family
may miss a 3 pp difference. Simulate clustered sensitivity before launch; do
not lower thresholds to chase significance.
A useful larger model requires ≥5 pp gain over S, lower bound >0, positive
both languages and ≥2 starts, FS regression ≤3 pp. For the shape comparison
require an interval excluding zero and ≥3 pp absolute difference; otherwise
unresolved, not equivalent. Report censoring prominently; no convergence claim
if any fit is censored. No extrapolation to human comprehension.

Secondary: same 5k, 15k and 30k snapshots, stop vs selected, optimizer updates,
examples, counted work, training seconds, peak bytes and cost to selection
**and** stop. Count forward+backward FLOPs/update with one pinned counter,
including auxiliary losses; list omitted ops. At common budget `30,000 ×
min(cost)` save each shape at `floor(budget/cost)` steps; all must reach it.
Fix training padding at 134 passage / 30 question tokens in all arms; reject
overflow, never truncate. Omitting unused inference-only routing in the
benchmark's direct path changed the CPU counted forward/backward FLOPs to
S 5,846,962,176, W 24,157,507,584 and D 27,005,359,104 per update. Recheck
these exact counts in the worker; this counts supported matrix operators,
not optimizer, elementwise, communication or validation costs.
Corresponding cuts: 30,000 / 7,261 / 6,495. Different learning-rate
phases make this a resource comparison, not evidence of equal convergence. Report FS/US/FH/UH, single-member,
query, joint, broad, stable, status and modifier outcomes, teacher interventions,
core and both canonical decoded strings from one shared predicted pass.
Measure frozen gold-core ceiling on the same panels only at final scoring.
Only one scripted locked readout across prespecified snapshots, after release,
terminal-state verification and selection receipt. No reopening for tuning.

## Resource and integrity gates

Before requesting allocation: source, bank, tests, timing/stop code, manifests,
exact parameter and FLOP counts, deterministic resume fixtures, validation and
CPU readout dry run, storage plan, reviewer receipts and hard spending limits.
One integrated pilot and one conditional training phase under the same approved
deadline. Benchmark all shapes, monitor passes, checkpoint publication/restore,
startup, transfer and release. One tier for the cohort. Use controller-side
verified storage, idle-account and noninteractive storage probes, immutable
deadline and two latest durable generations, no automatic retries or extensions.

Main fits require 540k–1.08M updates plus 90k tuning. Integrated pilot uses
only dummy inputs, reserves the full training tensor volume plus both monitor
panels, tests recapture, independent stopping, an eager check across warmup
and LR reduction, and times three 36-tick windows and a full monitor pass.
Require remaining time above 1.35 × (65,000 × slowest measured seconds/tick
+ 63 × seconds/full check) plus publication/restoration and operational
reserves. Use full-size and small restored publications to fit nonnegative
fixed and byte costs, provisioning 49 transactions and 7×310 + 19×410 +
4×102 + 410 MiB, plus 900 seconds. This is a safety estimate, not a guarantee.
Recheck remaining projected work at rolling boundaries; immutable release
margin and external guard take precedence. Never assume an early plateau.
Save the active cohort every 2,500 steps, including best weights, cursors,
RNGs, LR, patience and metrics. At each individual stop separately persist
final and selected weights, optimizer, cursor and decision receipt. **Separately archive**
immutable weight-only snapshots at exactly 5k, 15k, 30k, each off-grid FLOP
cut and at selection and stop. Trigger on the exact optimizer cursor before
another update; verify each archive with an independent hash and restore.
These files are exempt from rolling two-generation pruning; deduplicate only
identical states, retaining all aliases. Reserve up to six FP32 copies per fit
(~605 MiB total before serialization), plus rolling trios, staging and receipts.
Sharded storage uses separate rolling and immutable receipts. Selected is
final only at stop; earlier provisional bests are in rolling saves. No automatic
campaign recovery. If infeasible, return a revised design for approval, not
selected partial results. Account for prior training, authoring, tuning, CPU
evaluation and storage separately.

## CPU reproduction

Use the verified 18B v2 pack and the earlier 18X and 18Y reader panels as
collision-only inputs. No old panel score enters training. With one CPU thread:

```sh
python -m scripts.s18z_capacity
python -m scripts.s18z_prepare prepared/s18z --prior prepared/s18x/frozen prepared/s18y
python -m pytest -q tests/test_s18*.py tests/test_train_s18*.py tests/test_bench_s18z.py
```

Worker `scripts/train_s18z.py` follows the 18Y plan/ack interface with empty
parent, `stream.pt` as prepared.pt and no locked files. Reproduce the one
CPU readout using `s18z_report.read_locked` after all fit and partner pins
verify. Fresh AI authors supplied 320 unfamiliar triples. English and Spanish
AI reviews and second passes informed `s18z_fix_*` and `s18z_reviewed`.
Preamble edits prevent identical assertion pairs but do not establish syntax
novelty. The final bench/branch ambiguity fix changed only the Spanish monitor
passage render and corresponding labels; training and locked tensors matched
across builds. Normalized prompt and BPE checks passed on 480,000 training
rows and the new panels against prior reader panels. Earlier canonical keys
are reserved by metadata only. CPU sensitivity (seed 18043, 1,000 trials per
cell) selected D for a simulated true 3 pp D−W advantage in 27.1% / 10.5%
of trials at within-frame difference ICC .05 / .20. These are scenarios, not
power guarantees.
