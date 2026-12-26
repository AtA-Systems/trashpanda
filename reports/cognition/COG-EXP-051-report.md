# Stock 0.5B coder: function completion and paired maintenance

Owner: [COG-EXP-051](../../docs/research/record/COG-EXP-051.md) · [Evidence](../../docs/research/evidence/COG-EXP-051-evidence.md)

## FP32 baseline

[Unmodified Qwen2.5-Coder-0.5B-Instruct](COG-EXP-051-fp32.json) passed **91/164 (55.49%)** original HumanEval tasks with greedy decoding. There were 64 assertion, eight runtime and one syntax failure; one answer reached the cap. This meets the preregistered floor and headroom criterion for future experiments, not the scale-up criterion. These are stock capabilities, not a gain from retraining. The nearest higher chat entry in the [029 reference panel](../../docs/research/evidence/COG-EXP-029-evidence.md) is StarCoder2-15B-Instruct-v0.1 at 67.7% (+12.21 points); that limited panel has no lower chat entry. The harnesses differ.

On the separate two-module panel, public and full passes were 0/24 plain and 0/24 negative, with 0/24 issues passing both ways. All 48 answers failed format before execution, with no cap, syntax verdict or hidden regression. Each contained only two triple-backtick delimiters rather than the four needed for two fenced modules. For example, the first plain answer combined the callback helper and caller in a single block. This measures failure to meet the output contract, not 48 observed logic errors. No splitting or post-hoc repair was applied.

| FP32 panel | Tokens | Generation s | Tokens/s | Peak allocated GiB |
|---|---:|---:|---:|---:|
| HumanEval | 32,422 | 238.70 | 135.83 | 2.50 |
| Maintenance | 3,203 | 22.67 | 141.31 | 2.36 |

Load and prompt preparation took 22.77 seconds, resident allocation 1.84 GiB. Token rates are aggregate across batches. No training memory claim follows from these inference peaks.

## NF4 attempt 1 — unscored

The benchmark host returned HTTP 503 before model loading. No answers were generated. The runtime was released. This is not a quantization outcome.
