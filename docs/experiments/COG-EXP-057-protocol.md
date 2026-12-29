# Three-way execution after direct editing

Owner: [COG-EXP-057](../research/record/COG-EXP-057.md)

## Question and endpoints

Does the final [056 pass](COG-EXP-056-protocol.md) improve generated Python over the original donor? How much does disrupting the same coordinates cost without training? This is a directional comparison, not a test against random-location training. Use fresh Qwen2.5-Coder-0.5B-Instruct (Apache-2.0), revision `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`, in FP32 for each arm, in this order:

1. **stock**: unchanged. Generate only the new repairs. Reuse [051 FP32](../../reports/cognition/COG-EXP-051-fp32.json), SHA-256 `91a131f43fd28e86f50c32a6befdb9dc5b8bf4c84041b9dd58088fef094096e9`, for the two previously completed panels.
2. **scramble**: on stock, shuffle only the 2,903,040 original values selected in 054. Use one CPU PyTorch generator seeded 5701, one sequential randperm per flattened slice in 056 layer and gate/up/down order (down transposed). Preserve each slice’s bitwise multiset. Coincident equal values need not change. No training.
3. **trained**: copy in the verified step 26,614 values only. Require all four part hashes, history and state from the [056 receipt](../../reports/cognition/COG-EXP-056-refined.json), not an interim optimum.

[Weight application](../../scripts/ms8_weights57.py) checks all 66 slices and the stock hash after substituting original selected values in scratch memory. Require the selected value digest and changed counts for trained, zero changes for stock and changes in every slice for scramble.

## Execution and interpretation

Use the [051 environment and grading rules](COG-EXP-051-protocol.md), one Tesla T4, seed 42, SDPA, TF32 off, greedy decoding, left padding, batch 16, one attempt per prompt. No feedback. Keep panels separate:

- Primary: HumanEval first-generation passes /164, cap 768. Use identical pinned input IDs and WASI grader. Report paired gains, losses and ties for trained versus stock, scramble versus stock and trained versus scramble.
- Debugging: [24 repository-authored repairs](../../scripts/ms8_small_repairs.py), eight per difficulty, cap 768. Provide the starter, specification and public assertion only. Require one complete fenced Python block under the [extractor](../../scripts/ms8_repair56.py). Report public and full passes /24, including public-only successes and invalid format. Run each applicable verdict twice; unstable is not a pass. Compare identical prompt hashes. These fixtures predate 056; synthetic tests cannot establish semantic independence or exhaustive correctness.
- Maintenance: 24 two-file issues with two leads each, cap 1,024. Report public and full passes /48 and both leads full /24. Count pairs by issue. Separate format failures from regressions.

Run HumanEval then maintenance then new repairs on modified models. A higher primary count than stock is a directional gain only; report repair regressions even if that count increases. Do not pool scores, infer convergence, claim optimal targeting or extrapolate to frontier equivalence. Shuffle damage measures sensitivity to this permutation, not how much capacity was unused.

## Replay and stopping

Use [the runner](../../scripts/ms8_compare57.py) from the repository root: `python -m scripts.ms8_compare57 ARM > PRIVATE.jsonl`. For trained, place the four verified parts under `runs/tp8-train-056/refined/26614/`. After release use `python -m scripts.ms8_compare57 ARM --grade PRIVATE.jsonl` with the 051 WASI assets. Never execute answers natively. Require complete streams, double grading of the reused harness on new outputs and matching sanitized replay. Publish only counts, verdicts, hashes and resource metadata; no private streams, checkpoints or benchmark text. Retain the HumanEval license and source restrictions from 051.

One allocation attempt per arm, at most 60 minutes each including setup, release and verification. Reserve 1,000 seconds for cleanup and grading; never start without the full hour before 27 December 2026, 9:17 PM CST. No retries or concurrent allocations. Verify release and separately publish and report each arm before the next. On failure preserve evidence, report and stop without partial scores. Hold for review after these three endpoints.
