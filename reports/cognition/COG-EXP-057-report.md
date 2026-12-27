# Coding after direct edits and a matched shuffle

Owner: [COG-EXP-057](../../docs/research/record/COG-EXP-057.md)

[Protocol](../../docs/experiments/COG-EXP-057-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-057-evidence.md)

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
