# MS5C.3 · Rebalanced practice versus explicit equality

After [diagnostic A](cognition-ms5c3-probe.md), compare two interventions to a matched original. This is a clean-field optimization and generalization diagnostic, **not** qualification. No inference with language partners, reasoning training or swap. Never use spent outcomes to tune these fits. Keep the 640 reserved swap groups and all remaining two-person groups untouched.

## Arms and controls

Three fresh fits per arm, seeds 18001–18003. Each starts with identical shared tensors at a given seed. All use the [C.2](cognition-ms5c2.md) decay schedule, optimizer and fixed work: 200k updates, repeating 5,000 batches of 24 forty times. Fused AdamW, deterministic FP32, 0.01 weight decay, norm cap 1, 0.0006 through 50k followed by 150 cosine blocks of 1k ending at 0.00006. No restart. Snapshot and validate every 5k, verify optimizer counters and scalar rate every 1k. No early stop.

- **Original:** categorical core, original practice, matched to C.2 decay. Report whether snapshot tensors reproduce that run.
- **B, balanced:** same core. Resample only existing comparison examples within the same 161 unordered query pairs to reach 310 or 311 occurrences per pair per pass. Freeze familiar and single-assertion rows. Preserve task structure, query predicate, target status or named side, fact count and repeated-edge inversion class per slot. Deterministic minimum-cost flow and seeded reassignment (19017); see [implementation](../../scripts/ms5c3_balance.py). This tests resampling as a package: duplication, distinct examples and name exposure can change together.
- **C, equality:** original practice, same external interface. Existing equality core adds a trainable projection of all field-to-query equalities (64 × 96 = 6,144 additional weights); neither rule nor answer is supplied. Increased capacity and inductive bias are not separated. No combined arm, no interaction estimate.

## Measurements

Fresh validation and confirmation seeds 19018/19019. Same C.2 design: each has 9 × 64 comparison pairs and 7 × 128 familiar items. Direct reversals have a distractor; no singles. Exclude complete groups in either practice, earlier panels, all 512 A groups and swap reservations. Familiar rows measure retention. Primary: 200k exact supplied-code pair count out of 576 for B and C each versus original, per seed and pooled, including breaks/fixes. Also compare C versus B. No start replacement, no treating repeated assignments as independent worlds. Report per-family, familiar, seen/partial/unseen query pair and late stability diagnostics. Both members required. Secondary: 50k and validation-selected weights, equal-family macro then lower family-average NLL then earlier step. C.2 late stability: final ten checks, ≤1 pp macro spread and ≤3 pairs or ≤6 familiar rows per family range. No post-hoc promotion or gate change.

One T4, 60 minutes including transfer and release, 2,400 seconds fitting. Freeze hashes before launch. No retries or replacement. Verify and lock 360 weights, publish immutable bundles and verify restore, release before one two-thread CPU confirmation (≤600 s). Reuse only inference weights, not optimizer resumes.

## Portable commands

Use the [C.2 preparation](cognition-ms5c2.md) output `PRACTICE` (its train directory), original MS5A `INPUT`, the published A exclusions and a fresh `STUDY` destination. Preparation uses NetworkX 3.7. Do not send confirmation to the trainer.

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m scripts.ms5c3_prepare INPUT PRACTICE STUDY
# Only on separately authorized T4, with source and STUDY/train
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -B -m scripts.train_ms5c3 STUDY/train STUDY/raw
# After verified transfer
uv run --no-sync python -B -m scripts.ms5c3_report lock STUDY
# After publication, restore verification and release
timeout 600 uv run --no-sync python -B -m scripts.ms5c3_report evaluate STUDY NEW_RESULT.json
uv run --no-sync python -B -m scripts.ms5c3_report verify NEW_RESULT.json
```
