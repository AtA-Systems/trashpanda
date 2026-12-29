# One-shot Python function generation on a Tesla T4

Owner: [COG-EXP-029](../../docs/research/record/COG-EXP-029.md)

**The Trashpanda hybrid (TIT) failed the transfer criterion.** It passed 128 tasks, 12 fewer than stock Instruct and the quantized coding specialist. Only one hybrid response hit the limit. Its score was 14.65 points below the published GPT-4o figure, not a matched gap.

**Quantized Qwen2.5-Coder-7B-Instruct (C7) passed 140 of 164 original HumanEval tasks.** None reached the 768-token cap. This measures short standalone functions, not repository engineering. Public training exposure is unknown.

## Results

The [published chat panel](../../docs/research/evidence/COG-EXP-029-evidence.md#published-comparison-panel) uses a different harness. Neighbors are strict before rounding. C7 was numerically 1.83 percentage points below Claude 3.5 Sonnet (June 2024, 87.2%) and 7.33 below GPT-4o (August 2024, 92.7%). These are not controlled performance gaps or estimates for newer assistants.

| Arm | Pass@1 | Published below | Published above |
| --- | --- | --- | --- |
| C7 | 140/164 (85.37%) | CodeQwen1.5-7B-Chat (83.5%) | DeepSeek-Coder-V2-Instruct (85.4%) |
| III | 140/164 (85.37%) | CodeQwen1.5-7B-Chat (83.5%) | DeepSeek-Coder-V2-Instruct (85.4%) |
| TTT | 8/164 (4.88%) | None in panel | StarCoder2-15B-Instruct-v0.1 (67.7%) |
| TIT | 128/164 (78.05%) | DeepSeek-Coder-6.7B-Instruct (74.4%) | Codestral-22B-v0.1 (79.9%) |

| Arm | Assertion | Runtime | Syntax | Timeout | Capped |
| --- | --- | --- | --- | --- | --- |
| C7 | 19 | 5 | 0 | 0 | 0 |
| III | 18 | 3 | 3 | 0 | 3 |
| TTT | 0 | 156 | 0 | 0 | 156 |
| TIT | 27 | 7 | 2 | 0 | 1 |

FP16 Qwen3-4B Instruct (III) tied C7 overall. Each passed eight tasks the other failed, with 148 matching pass/fail outcomes (difference 0.00 percentage points, paired 95% interval −4.88 to +4.88). This does not establish equivalence. III used more peak memory but finished generation sooner in these sessions. The two configurations differ in model family, size, precision and template.

The stock Thinking control used the same Instruct prompt tokens as III. All 156 capped responses yielded empty extracted code and were classified as runtime failures; all eight uncapped responses passed. Against C7, TTT had zero unique passes, 132 losses and 32 ties (−80.49 points, paired 95% interval −86.59 to −74.39). This measures failure to deliver code under this short interface, not native long-reasoning ability.

## Paired hybrid results

All three FP16 configurations had the same input digest. Wins and losses count uniquely solved tasks. Differences and paired 95% intervals are in percentage points.

| Contrast | Wins | Losses | Ties | Difference | Interval |
| --- | --- | --- | --- | --- | --- |
| TIT vs III | 5 | 17 | 142 | −7.32 | −12.80 to −1.83 |
| TIT vs TTT | 120 | 0 | 44 | +73.17 | +66.46 to +79.88 |
| TIT vs C7 | 6 | 18 | 140 | −7.32 | −13.41 to −1.83 |

## Diagnostic examples

These post-hoc examples are the first C7 assertion and runtime failures by ID. They do not change the score.

- **HumanEval/10: valid but not shortest.** The function checked the empty suffix first, immediately accepting it as a palindrome. In a separate sandbox probe, input `ab` produced `abba` instead of the shorter `aba`. A test checking only symmetry and prefix would miss the defect. III passed the original tests for this task.
- **HumanEval/32: unavailable dependency.** The proposed polynomial solver imported NumPy, absent from the standard-library-only guest. The runtime failure does not establish whether its numerical method would work with that dependency.

The first different outcomes by ID in each direction, as registered, were tasks 10 and 69. TIT passed task 10 and returned the shorter palindrome in the independent probe. On task 69, TIT selected the first eligible number instead of the largest. It failed a sandbox check expecting 2 for `[1, 2, 2]` but passed for `[2, 2, 1]`. C7 passed both. These additional probes do not change the benchmark score.

## Resources

Load includes prompt preparation. Generation uses batches of four; peak allocation is PyTorch GPU memory. Grading runs separately on CPU after the T4 is released.

| Arm | Load (s) | Generation (s) | Peak GiB |
| --- | --- | --- | --- |
| C7 | 162.32 | 1188.10 | 6.59 |
| III | 123.66 | 963.50 | 8.23 |
| TTT | 133.80 | 2445.66 | 8.23 |
| TIT | 204.88 | 581.30 | 8.23 |

[Protocol](../../docs/experiments/COG-EXP-029-protocol.md) · [Receipts](../../docs/research/evidence/COG-EXP-029-evidence.md#receipts)
