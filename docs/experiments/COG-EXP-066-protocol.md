# Matched sparse control design and B training

Owner: [COG-EXP-066](../research/record/COG-EXP-066.md)

## Separate campaign and estimands

A new authorization covers at most **46,800 cumulative seconds** of one Tesla T4, not a reset of any earlier study. Charge each interval from just before requesting a runtime through verified release including provisioning, dependency setup, model loading, training, storage waits and inference. Exclude offline preparation, grading and publication only while released. Persist start before each request; refuse overlapping, missing-release or inconsistent ledgers. No extra GPU, automatic extension or repeat A. Verify, commit, push and report each outcome before the next attempt. Stop at the cap or user stop. If the budget is insufficient, leave remaining work unstarted.

| Order | Coordinates | Initial selected values | Scope |
|---|---|---|---|
| A | 061 reclaimed | positive zero | reuse [062](COG-EXP-062-protocol.md), [064](COG-EXP-064-protocol.md), [065](COG-EXP-065-protocol.md) |
| B | random | positive zero | this training registration only |
| C | 061 reclaimed | stock | later registration |
| D | same random as B | stock | later registration |

Before seeing B outcomes, fix the order B training and evaluation, then C and D likewise, budget permitting. Each evaluation will use the original 064 MBPP and 065 HumanEval, two-file and single-repair settings, final checkpoint only. No new test selection or pooling. Compare A vs B and C vs D for location at fixed initialization, A vs C and B vs D for initialization at fixed location. For each generation panel report net change and paired gains/losses against stock and between available cells, plus retention of stock passes. Report repair and format outcomes separately. One mask draw and training seed, reused panels and noncontemporaneous A limit inference. B vs A includes any difference in initial damage from zeroing; no untrained random-zero run is authorized. Do not assume the random mask is behavior-preserving.

## Mask and training

Use [the matched scalar runner](../../scripts/ms8_train66.py). Reconstruct the original four pinned 060 round-16 parts exactly as in 062. From the ascending reference indices obtain the 72 per-matrix counts in layer order, gate/up/down, flattened row-major. Starting once with Python `random.Random(6601)`, draw 23-bit unsigned integers, rejecting values at least 4,358,144 and duplicates within that matrix until its count is reached. Sort each set and add matrix offsets. Do not exclude overlap with A. Ascending int64 little-endian SHA-256 `544cec2ca0de5da7a2916cb2009e3c4691a2f3a80920373d35f921b521f501e6`. The [test fixture](../../tests/test_ms8_train66.py) also records the counts. Offline verification found 517 shared locations and no originally zero selected value. Check original selected FP32 digest before training.

Adopt the [062 model, corpus, licensing, runtime, optimizer and archive checks](COG-EXP-062-protocol.md), not its expired deadline. B starts all 273,802 selected values at physical positive zero. Freeze all other 493,758,966 values. Seed 42, deterministic FP32, no TF32, clip 1, AdamW at 1e-5 with decay 0.01, same 26,614 examples in the same order, one update each. Fixed exposure, not a convergence claim. No adapters, evaluation, retuning or checkpoint selection. Require pristine stock and hook parity gates. At every boundary verify actual selected values, at least one nonzero per matrix and frozen identity in scratch. Receipt field `changed` counts nonzero values, not differences from stock. Archive all four parts off machine, recover and reload exactly before continuing.

## Replay and stopping

Call `run(directory, checkpoint, "b", mask_folder)` with the 062 callback and fresh output path. Save its return as result.json. After release verify using `OMP_NUM_THREADS=1 python -m scripts.ms8_train66 b DIRECTORY --mask MASK_FOLDER`, then independently check 26 boundaries, 104 parts, source hashes, histories, timing and release. No private checkpoints, raw corpus or storage receipts in Git.

Require successful noninteractive storage probe, no active session and at least four remaining T4 hours before training. One attempt, maximum the lesser of 4 h 15 min and remaining allocation, reserving ten minutes for release. On failure preserve and publish evidence, no retry or partial endpoint. Earlier storage, launch or recovery budgets do not carry over.
