# MS5C.1 · The new readers improved, but all three failed on direct reversals

**21 December 2026 · COG-RQ-019 · No qualifying reference.** The selected readers answered 1,445/1,728 comparison pairs correctly (83.62%) versus 159/1,728 for the original core behind the same language partners. All three passed familiar-task retention. None reached the required 63/64 on direct reversal, even with correct supplied fields. Do not promote a start or train a reasoning core. [Decision 048](../../docs/research/record/COG-J-048.md).

**Where the errors arose.** With the selected reader, the complete answer codes from both input languages matched those from supplied fields on every row, including wrong answers. All four generated routes had the same per-family success counts as the supplied-field reader. Deterministic direct lookup returned the right answers on all 1,728 comparison pairs per input language, and all supplied meanings decoded correctly. There were two imperfect selected-encoder paired readings on confirmation (Spanish 18001 scope, English 18002 polarity), neither changing a reader code. The observed failures already occur inside the learned core; this does not identify their training cause.

**Why duration alone is an incomplete explanation.** Supplied-field successes across the nine comparison families rose from 665/1,728 at 5k to 1,393/1,728 at 50k. But the three indirect families went from 428/576 to 391/576. Selection recovered 445/576, far above the original 0/576. Of 1,152 individual indirect cases, the selected cores correctly abstained on 930, made 151 unsupported assertions and returned the wrong status on 71. Across the two fully answerable families they also falsely refused 40 of 768 individual cases. More training did not improve all capabilities together.

The strongest start, 18002, scored 540/576 on comparisons but still missed direct reversal by five pairs. It was also still improving by the patience criterion at the budget limit. None of the three fits met the stability criterion. A plateau, when present, was not evidence that updates had stopped damaging previously acquired behavior.

## Separate CPU diagnostic

[Protocol](../../docs/experiments/cognition-ms5c1-run.md) · [Counts](ms5c1-probe.json) · [Probe](../../scripts/ms5c1_probe.py). On fresh material disjoint from MS5C.1 practice, validation, confirmation and future swap groups, the frozen encoders returned all facts with their original multiplicity and the query on **384/384** repeat readings. On scope they achieved **382/384**; lookup on those fields gave **383/384**. Each denominator represents 64 matched assignments read by six encoders. Both misses were four-record cases. Spanish 18001 preserved enough for direct lookup, English 18002 did not. The three-record scope stratum passed 32/32 in all six cells; the four-record minimum was 31/32. No core was called. Seed 19014, 19.91 seconds on two local CPU threads. The probe is spent and did not enter selection.

## What the experiment tests

[Design](../../docs/experiments/cognition-ms5c1.md) · [Execution lock](../../docs/experiments/cognition-ms5c1-fit.md) · [Inventory](ms5c1-plan.json) · [All trajectories and counts](ms5c1.json). We held the six MS5B.2B encoders and corresponding original decoders fixed, replacing only the reader. The new reader saw clean event records, the query and direct answers, never language tokens or inferred conclusions. A chain without explicit support for the requested comparison requires “not specified.” Unlike that missing case, mutually contradictory support for the queried pair requires “conflicting information.”

The three new fits used initializations 18001–18003, 260,182 parameters each, ten passes over the same 5,000 batches of 24 (120,000 examples per pass). Each fit received 50,000 updates regardless of patience. Half of the 50,000 comparison examples per pass had a named answer; the other half split into 15,000 missing and 10,000 conflict examples. The remaining 70,000 examples retained familiar operations. The original-core contrast changes education and optimization together. Only the new trajectories provide within-run duration comparisons.

Validation and confirmation each contain 576 comparison pairs (nine families of 64) and 896 retention rows (seven families of 128). Previously evaluated comparison people sets and 640 downstream groups were excluded from comparison training. Assertions, names and templates can recur. In familiar tasks, 9–114 of 128 confirmation structures per family also occurred in practice. Those scores measure retention, not novelty. This is a bounded direct-reading task, not learned transitivity, open prose, or a completed core swap.

## Fixed-work and selection comparison

Macro joint success in percent, equally weighting 16 families then three starts. Each comparison unit requires both members. Supplied = exact answer codes on correct fields. EN/ES codes = exact answer codes on predicted fields. EN/ES both = both generated languages correct for that input language. Retention uses individual items. Qualification requires every gate separately, not these averages.

| Core | Supplied | EN codes | ES codes | EN both | ES both | Starts passing both sets of gates |
|---|---:|---:|---:|---:|---:|---:|
| original | 47.84 | 47.84 | 47.84 | 47.84 | 47.84 | 0/3 |
| early | 64.44 | 64.44 | 64.44 | 64.44 | 64.44 | 0/3 |
| final | 89.03 | 89.03 | 89.03 | 89.03 | 89.03 | 0/3 |
| selected | 90.71 | 90.71 | 90.71 | 90.71 | 90.71 | 0/3 |

## Confirmation by comparison family

Totals out of 192 (64 assignments read by three starts, not 192 independent worlds). The first three columns show supplied-field answer-code success. Remaining columns use the selected policy. Each generated-language column requires both outputs, not just one route.

| Family | Original | 5k | 50k | Selected | EN codes | ES codes | EN both | ES both | EN lookup | ES lookup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| direct | 66 | 10 | 165 | 164 | 164 | 164 | 164 | 164 | 192 | 192 |
| independent | 93 | 83 | 175 | 176 | 176 | 176 | 176 | 176 | 192 | 192 |
| edge | 0 | 148 | 137 | 145 | 145 | 145 | 145 | 145 | 192 | 192 |
| reconnect | 0 | 135 | 117 | 144 | 144 | 144 | 144 | 144 | 192 | 192 |
| mixed | 0 | 145 | 137 | 156 | 156 | 156 | 156 | 156 | 192 | 192 |
| conflict | 0 | 12 | 165 | 163 | 163 | 163 | 163 | 163 | 192 | 192 |
| repeat | 0 | 20 | 165 | 167 | 167 | 167 | 167 | 167 | 192 | 192 |
| scope | 0 | 41 | 168 | 159 | 159 | 159 | 159 | 159 | 192 | 192 |
| dimension | 0 | 71 | 164 | 171 | 171 | 171 | 171 | 171 | 192 | 192 |

### All selected-policy failures by start

The same count applied on supplied codes, predicted codes in each language and generated answers in all four routes. Each main family needs 52/64 except direct, which needs 63/64. Scope additionally needs 26/32 within each stratum. Direct strata are descriptive only.

| Start | Direct (single + distractor) | Other failed families | Scope stratum failures |
|---|---|---|---|
| 18001 | 57 (28 + 29) | edge 37, reconnect 44, mixed 51 | equal 25/32 despite 52/64 overall |
| 18002 | 58 (30 + 28) | none | none |
| 18003 | 49 (25 + 24) | edge 45, reconnect 39, mixed 44, scope 50 | unequal 24/32 |

Selected familiar-task supplied answers were correct on 2,683/2,688 rows. All per-task retention floors passed. On every start, query-only scored zero direct reversal pairs on supplied queries, and all blank-core answers were rejected. Both controls failed the comparison gates. Reinstalling the original core reproduced its original tokens, codes and grids exactly. No language weights changed.

## Validation, not confirmation

Macro supplied-field accuracy, percent. The tie count includes the winner. A plateau means only that the smoothed score had not improved by the specified amount for 15 checks. Stability measures the last ten checks. Neither controls selection.

| Start | Selected step | 5k | 50k | Selected | Top ties | First plateau | Terminal plateau | Stable |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 18001 | 26000 | 63.23 | 88.09 | 88.92 | 1 | 30000 | True | False |
| 18002 | 45000 | 70.51 | 95.90 | 97.36 | 1 | — | False | False |
| 18003 | 49000 | 57.13 | 85.60 | 89.50 | 1 | 31000 | True | False |

Largest single-family declines, percentage points. The two endpoints both lie inside the stated window.

| Start | Window | Adjacent | Peak to trough |
|---|---|---|---|
| 18001 | 5000–50000 | reconnect 26000→27000: 29.69 | mixed 7000→24000: 43.75 |
| 18001 | 40000–50000 | reconnect 45000→46000: 23.44 | mixed 40000→47000: 29.69 |
| 18002 | 5000–50000 | conflict 45000→46000: 34.38 | conflict 27000→46000: 34.38 |
| 18002 | 40000–50000 | conflict 45000→46000: 34.38 | conflict 45000→46000: 34.38 |
| 18003 | 5000–50000 | edge 25000→26000: 43.75 | edge 25000→26000: 43.75 |
| 18003 | 40000–50000 | mixed 49000→50000: 29.69 | mixed 46000→50000: 29.69 |

## Post hoc: exposure to the queried names together

[Audit](../../scripts/ms5c1_audit.py) · [Counts](ms5c1-audit.json). All 34 names appear in comparison practice, but only 161 of the 561 possible unordered pairs were queried. Holding out complete comparison groups does not necessarily hold out a two-person subquery from a larger group. We classified the already recorded confirmation pairs by whether the two names in each query occurred together as a comparison query during practice, ignoring predicate, order and answer. No rescoring of models or new checkpoint selection.

| Start | Both queries seen | Neither seen | One seen (scope only) |
|---|---:|---:|---:|
| 18001 | 141/150 | 298/399 | 25/27 |
| 18002 | 148/150 | 368/399 | 24/27 |
| 18003 | 134/150 | 283/399 | 24/27 |
| Total | 423/450 (94.00%) | 949/1,197 (79.28%) | 73/81 (90.12%) |

The difference has the same direction within all nine comparison families pooled over starts. Only four of 64 direct-reversal assignments had a previously queried pair. All three readers succeeded on those four. The other 60 account for all 28 direct pair failures across starts. These are small, unequal, nonrandom strata. Name frequencies, graph structure, training restrictions and query exposure covary. This is a hypothesis about generalization, **not** proof of memorization or a reason to expose protected pairs. The audit uses only the retained pack and logs and verifies that English comparison grids and lookup were exact before deriving targets from them. To reproduce, run `uv run --no-sync python -B -m scripts.ms5c1_audit STUDY_DIR reports/cognition/ms5c1.json NEW_AUDIT.json` in the environment below.

## Resources and recovery

One Tesla T4 (15,637,086,208 bytes VRAM; peak Torch allocation 328,642,560 bytes), Torch 2.14.1+cu130, CUDA 13.0. Training and validation took 124.33 s of 2,400 s; 231.10 s from allocation request to release against 3,600 s. Account balance 794.41 → 794.34 compute units, with a separate CPU session active; not isolated billing. All 150 snapshots were hash-checked and loaded strictly. All ten trajectory shards were published, restored and compared byte-for-byte before release. No retries, interruptions or recovery. Training upload SHA-256 `eb7de98b8f047ad24e47dcb1642f49f6a8cfa780427b970be82f03f793854d2e`. Confirmation after release took 71.80 s in the runner (73 s wall of 600 s), two local CPU threads, Intel Core i9-10900KF, Python 3.12.3, Torch 2.15.0+cpu. Offline reduction from raw observations was byte-identical.

## Verification

From the repository root, in the research environment:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m pytest -q tests/*ms5c*.py
uv run --no-sync python -B -m scripts.ms5c1_plan reports/cognition/ms5c1-plan.json
uv run --no-sync python -B -m scripts.ms5c1_report verify reports/cognition/ms5c1.json
```

The [verifier](../../scripts/ms5c1_report.py) rederives the selections, tie counts, decline diagnostics, weight mapping, count consistency and gates. The [reducer](../../scripts/ms5c1_reduce.py) uses per-route, per-family counts; `vs_original` and `vs_early` list broken and fixed assignments. Errors count individual examples, not pairs. The `wilson95` tables give descriptive percent intervals indexed by denominator then success count. Do not treat repetitions of the same assignments across starts or languages as independent. `gold` denotes supplied fields, not an answer bypass; `en_es` denotes English input and Spanish generated output. `equal` is the four-record scope stratum; `unequal` has three records.

Public checks do not reconstruct raw grids or weights. With those artifacts retained, `build` with a new report filename replays the reduction only. For a separately authorized replication see the execution lock and use new destinations. All tested panels are spent.

Parent `872b0005076fdb42d17c6b259ef7564f6b11bd3d` plus these source and protocol SHA-256 pins recorded before fitting:

```text
c7d19978549197372d68f58192b784e25ce53b311916ee2eb2d26e1dd60f0c0a  scripts/ms5c1_eval.py
61d4b9d702b12df61e241e3d78f0650fe490e826c5bfb0e673ae2ab31195197e  scripts/ms5c1_monitor.py
62d781ad3c02fca23e7ea8c97cf734ff81b69193feb8c4f3e90d9f018e35028f  scripts/ms5c1_plan.py
d1bd1a923a8213d2e0794074e71df23829e972bc8a31badbee8f2884b7eb3b64  scripts/ms5c1_practice.py
c005c57a68bb2075181fcb37a7f87c6151ab5cfdc6b5fa72c13270b0b02b789c  scripts/ms5c1_prepare.py
2db9a011366c49df232248fdd262e44e911d41179a7d1bf307c0727abc33757d  scripts/ms5c1_probe.py
2e62da8ac2b4e5fd90261e7094b9a2c76c62a4f3f77592deeaed4e700bc66f48  scripts/ms5c1_reduce.py
2257519892eb44dc78f6d22b6f142824bb84dd52a5aae829ebb36cd332a5302f  scripts/ms5c1_report.py
a5e101b96bd125c486cd0173eef9d9035934042b21fe6b1afdf053c318ec495c  scripts/ms5c_preflight.py
2d737f941434475dfc63ad14c26f8fc55651b8d82075e6919cd82ed44bab6225  scripts/ms5c_worlds.py
d4a632dfc2856b8529447da0c3ddde60cd95768e420a814598099f903b2c76a2  scripts/train_ms5c1.py
f23e1d9bd91ea333be8c9b289560bf053e047837dcd23dba5ae9ef76151d9aa7  docs/experiments/cognition-ms5c.md
ef5610b5f58a3d551a063baa9a0e212e945bcafdde1a8b1c934e37bfc3a959e4  docs/experiments/cognition-ms5c1-fit.md
0dccbf3b3b32f2c98de718efbae8b2674646efc02b2d4501012ca65062b67f85  docs/experiments/cognition-ms5c1-run.md
fe33cf69e4c5e2813b36d9128855b45f207d1a7c327d486b935797ebe19fdb27  docs/experiments/cognition-ms5c1.md
165610a040cdf0d07e63821470d6c1ad42dae207307d7ec0f2241366b28bdf01  reports/cognition/ms5c1-plan.json
834cdb36b8bb44d29dfe7e8a654c386e75426cdeabbf69db582dd6c68759d73a  reports/cognition/ms5c1-probe.json
2eae7c80ade9135768ba9c5a7ff7c955a77a86532c95c21e6bc76b4336b19a1c  reports/cognition/ms5b2b.json
```
