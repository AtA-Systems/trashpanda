# Can a global channel budget with protection thresholds spare coding?

Owner: [COG-EXP-054](../research/record/COG-EXP-054.md)

## Design

A new exploratory paired screen, not a repeat of [052](COG-EXP-052-protocol.md). The earlier selection damaged coding more than its random control. Its results informed this design, so reuse of its 45 reference probes is development evidence, not independent confirmation. Keep both original masks. Never use these probe answers in a training or calibration split. No benchmark generation, training, endpoint selection or promotion here.

Use one stock Qwen2.5-Coder-0.5B-Instruct FP32 donor on one T4, identical model revision, environment, seed 42 and assistant loss as 052. [Code and calibration](../../scripts/ms8_precision.py) fix 92 prompts: plain lead for indices 4–35 of the 032 fixtures (32 distinct issues, four overlapping 052 calibration but not its probes), and 12 each English, reasoning, Portuguese, Japanese and facts. Translations share source sentences across languages. The longest sequence across calibration and probes has 403 positions. Exclude these 32 issues from future specialization training.

## Selection

For each example differentiate assistant-only mean cross entropy including EOS. At each down projection average absolute activation times gradient over (a) all positions and (b) only positions predicting assistant tokens including EOS. The latter includes the last prefix position and excludes earlier prefix positions. Normalize each view per example over all 116,736 channels across all layers. Average within group and store FP32 means for replay. Per-view averaging before normalization does not itself change the normalized ranking; position inclusion and global rather than layer normalization do.

In each of the two views require each protected group (code, English, reasoning) at or below its global 75th percentile (linear interpolation, ties admitted). For each view divide the equally weighted mean of Portuguese, Japanese and facts by the largest protected group mean plus `1/116736`. Rank eligible channels by the lesser of their two ratios, positive only, descending with lower layer then lower channel first on ties. Require 1,080 selections globally, no minimum per layer. Draw as many random channels in each layer as selected there, without replacement from that layer's sorted complement using one Python Random(42) in layer order. No activity matching. Fail closed on insufficient availability. Both selections correspond to 2,903,040 original coordinates. Do not tune cutoffs on results.

## Measurement and decision

Record fresh same-run stock for exact restoration and paired contrasts. Temporarily silence the selected channels before down projection, restore, then repeat for the matched random draw. All stock probe losses must return exactly after each removal. Same reference groups, means and paired coding issue signs as 052. Primary signal requires lower code NLL with selected removal than random, higher pooled translation/facts NLL than both random and stock, and neither English nor reasoning NLL above the corresponding random value. Report each contrast even on failure. Compare descriptively with 052, noting multiple simultaneous design changes, one random draw per design and reused probes. Do not infer execution, causal separation or training advantage. Freeze both lists regardless of result.

Run `python -m scripts.ms8_precision > private.jsonl` then after release `OMP_NUM_THREADS=1 python -m scripts.ms8_precision --verify private.jsonl` on CPU. Require 11 complete records, replay both masks from all six private score tensors, exact restoration checks, finite means and independent verification. Publish sanitized arrays of losses and indices only. One 45-minute budget including five minutes reserved for release and verification. Only transient transfer failure before header permits recovery after separate verified publication with backoff 60/120/240 seconds, at most three retries inside the first deadline. Require full headroom before 9:17 PM CST on 27 December 2026. No partial scores or repeated completed runs.
