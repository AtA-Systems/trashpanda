# Coding after direct edits and a matched shuffle

Owner: [COG-EXP-057](../../docs/research/record/COG-EXP-057.md)

[Protocol](../../docs/experiments/COG-EXP-057-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-057-evidence.md)

## Three-way comparison

The final [056 training pass](COG-EXP-056-report.md) produced **one more HumanEval pass than stock and one fewer full repair**. This meets the directional HumanEval criterion, but the paired results do not establish a reliable improvement in software engineering.

| FP32 endpoint | HumanEval /164 | Public repairs /24 | Full repairs /24 | Two-file public /48 | Two-file full /48 | Both leads /24 |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 91 (55.49%) | 7 | 2 | 0 | 0 | 0 |
| Scrambled stock | 88 (53.66%) | 5 | 2 | 0 | 0 | 0 |
| Trained | 92 (56.10%) | 5 | 1 | 0 | 0 | 0 |

HumanEval outcomes below are paired by task, with gains and losses from the perspective of the first model.

| Comparison | Gains | Losses | Both pass | Both fail | Net percentage points |
|---|---:|---:|---:|---:|---:|
| Trained vs stock | 18 | 17 | 74 | 55 | +0.61 |
| Trained vs scrambled | 22 | 18 | 70 | 54 | +2.44 |
| Scrambled vs stock | 11 | 14 | 77 | 62 | −1.83 |

### Final trained endpoint

Training gained one medium repair, `retry_batches`, but lost both stock solves, `badge_label` and `cheapest_slot`. On `badge_label` the trained answer described removing a leading marker but removed a trailing one instead, failing the visible example. Relative to scrambled stock it also gained one full repair and lost two. All 24 outputs met the required format. Nineteen failed the public assertion and four more failed hidden assertions. The two-file result is less informative: all 48 answers failed formatting.

HumanEval had 65 assertion failures and seven runtime errors. No trained generation hit its cap on any panel. Loading and weight verification took 33.18 seconds; HumanEval, two-file maintenance and repairs took 225.14, 18.73 and 12.70 seconds respectively. Peak PyTorch allocation was 2.52 GiB. Repairs used 2,619 generated tokens, about twice stock’s count, without improving correctness.

The experiment verifies that direct updates can change which tasks the model solves. It does not show that training these locations was preferable to training other weights. Shuffling is a disruption control, not an alternative training method. One training seed and one shuffle cannot establish a stable advantage, and none of these panels measures retention outside coding.

## Stock

The unmodified FP32 Qwen2.5-Coder-0.5B-Instruct passed **2 of 24** new repairs. All 24 answers met the single-block format and finished without hitting the token limit. Seventeen failed the visible assertion. Of the seven that passed it, five failed hidden assertions. For example, on `receipt_tail` the answer returned every line when asked for zero: Python treats negative zero as zero when slicing.

| Difficulty | Public /8 | Full /8 |
|---|---:|---:|
| Easy | 3 | 1 |
| Medium | 2 | 0 |
| Hard | 2 | 1 |

The two full passes were `badge_label` and `cheapest_slot`. The single-function panel exposes correctness errors that the two-file format failures obscured. Its tasks differ, so the score difference cannot be attributed to format alone.

The [051 FP32 baseline](COG-EXP-051-fp32.json) supplies HumanEval 91/164 (55.49%) and two-file maintenance 0/48 public, 0/48 full, 0/24 paired, with 48 format failures. Neither panel was regenerated for stock.

New repair generation used 1,305 tokens in 14.11 seconds with 2.15 GiB peak PyTorch allocation. Loading and audit took 24.35 seconds.

## Untrained scramble

Shuffling the selected values reduced HumanEval from 91 to **88/164 (53.66%)**, a loss of 1.83 percentage points. The net difference hides 25 changed outcomes: 11 gains and 14 losses, with 77 shared passes and 62 shared failures. Only 34 answers had identical text hashes. The scramble produced 59 assertion failures, 15 runtime failures and two syntax errors; two generations reached the cap.

Single-function repairs stayed at **2/24** but not on the same tasks. Both solved `cheapest_slot`; the scramble gained `freezer_alerts` and lost `badge_label`. Public passes fell from seven to five, three of which failed hidden checks. The other 19 failed publicly: ten runtime errors and nine assertion failures. All 24 met the format requirement and finished within the cap.

Two-file maintenance remained at zero public and full passes /48 and zero paired /24. There were 47 format failures and one runtime error (`hb-netstring`, plain). None reached the cap.

Loading and audit took 35.61 seconds. HumanEval, maintenance and repairs took 287.19, 42.15 and 9.96 seconds respectively, with a maximum PyTorch allocation of 2.52 GiB. This single permutation changed behavior substantially on individual tasks. A small net score change does not establish that these weights are dispensable.
