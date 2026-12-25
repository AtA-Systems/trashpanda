# One-shot Python function generation on a Tesla T4

Owner: [COG-EXP-029](../../docs/research/record/COG-EXP-029.md)

**Quantized Qwen2.5-Coder-7B-Instruct (C7) passed 140 of 164 original HumanEval tasks.** None reached the 768-token cap. This measures short standalone functions, not repository engineering. Public training exposure is unknown.

## Results

The [published chat panel](../../docs/research/evidence/COG-EXP-029-evidence.md#published-comparison-panel) uses a different harness. Neighbors are strict before rounding. C7 was numerically 1.83 percentage points below Claude 3.5 Sonnet (June 2024, 87.2%) and 7.33 below GPT-4o (August 2024, 92.7%). These are not controlled performance gaps or estimates for newer assistants.

| Arm | Pass@1 | Published below | Published above |
| --- | --- | --- | --- |
| C7 | 140/164 (85.37%) | CodeQwen1.5-7B-Chat (83.5%) | DeepSeek-Coder-V2-Instruct (85.4%) |
| III | 140/164 (85.37%) | CodeQwen1.5-7B-Chat (83.5%) | DeepSeek-Coder-V2-Instruct (85.4%) |
| TTT | 8/164 (4.88%) | None in panel | StarCoder2-15B-Instruct-v0.1 (67.7%) |

| Arm | Assertion | Runtime | Syntax | Timeout | Capped |
| --- | --- | --- | --- | --- | --- |
| C7 | 19 | 5 | 0 | 0 | 0 |
| III | 18 | 3 | 3 | 0 | 3 |
| TTT | 0 | 156 | 0 | 0 | 156 |

FP16 Qwen3-4B Instruct (III) tied C7 overall. Each passed eight tasks the other failed, with 148 matching pass/fail outcomes (difference 0.00 percentage points, paired 95% interval −4.88 to +4.88). This does not establish equivalence. III used more peak memory but finished generation sooner in these sessions. The two configurations differ in model family, size, precision and template.

The stock Thinking control used the same Instruct prompt tokens as III. All 156 capped responses yielded empty extracted code and were classified as runtime failures; all eight uncapped responses passed. Against C7, TTT had zero unique passes, 132 losses and 32 ties (−80.49 points, paired 95% interval −86.59 to −74.39). This measures failure to deliver code under this short interface, not native long-reasoning ability.

## Diagnostic examples

These post-hoc examples are the first C7 assertion and runtime failures by ID. They do not change the score.

- **HumanEval/10: valid but not shortest.** The function checked the empty suffix first, immediately accepting it as a palindrome. In a separate sandbox probe, input `ab` produced `abba` instead of the shorter `aba`. A test checking only symmetry and prefix would miss the defect. III passed the original tests for this task.
- **HumanEval/32: unavailable dependency.** The proposed polynomial solver imported NumPy, absent from the standard-library-only guest. The runtime failure does not establish whether its numerical method would work with that dependency.

## Resources

Load includes prompt preparation. Generation uses batches of four; peak allocation is PyTorch GPU memory. Grading runs separately on CPU after the T4 is released.

| Arm | Load (s) | Generation (s) | Peak GiB |
| --- | --- | --- | --- |
| C7 | 162.32 | 1188.10 | 6.59 |
| III | 123.66 | 963.50 | 8.23 |
| TTT | 133.80 | 2445.66 | 8.23 |

[Protocol](../../docs/experiments/COG-EXP-029-protocol.md) · [Receipts](../../docs/research/evidence/COG-EXP-029-evidence.md#receipts)
