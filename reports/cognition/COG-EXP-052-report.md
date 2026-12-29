# Selected channels carried more than translation and facts

Owner: [COG-EXP-052](../../docs/research/record/COG-EXP-052.md)

**The selection did not spare coding better than random removal.** Temporarily silencing the 45 highest-contrast channels per layer raised coding reference loss on nine of twelve issues relative to random removal. The selected channels also had much greater influence on translation and factual responses. This is evidence of differential sensitivity, not of unused capacity.

## Results

Mean assistant negative log likelihood in nats per token, lower is better. Differences use unrounded means. Each example gets equal weight within its panel. Both removals use the same stock Qwen2.5-Coder-0.5B-Instruct model in FP32. The [receipt](COG-EXP-052-paired.json) contains both frozen index lists and individual observations.

| References | Stock | Selected removed | Random removed | Selected − stock | Random − stock | Selected − random |
|---|---:|---:|---:|---:|---:|---:|
| Code, 12 issues × 2 leads | 0.67935 | 0.70102 | 0.67617 | +0.02168 | −0.00318 | +0.02486 |
| Translation and facts, 9 | 1.73051 | 5.41925 | 1.72620 | +3.68874 | −0.00431 | +3.69305 |
| Portuguese, 3 | 0.37912 | 5.74715 | 0.37260 | +5.36803 | −0.00652 | +5.37455 |
| Japanese, 3 | 1.45054 | 5.63213 | 1.42162 | +4.18159 | −0.02892 | +4.21051 |
| Facts, 3 | 3.36187 | 4.87848 | 3.38438 | +1.51660 | +0.02250 | +1.49410 |
| English, 6 | 1.77094 | 2.97885 | 1.99049 | +1.20791 | +0.21956 | +0.98835 |
| Reasoning, 6 | 1.83783 | 2.26690 | 1.93681 | +0.42906 | +0.09898 | +0.33008 |

Averaging both leads per issue, selected removal was better/tied/worse on **3/0/9** against random and **3/0/9** against stock. Random removal was **5/0/7** against stock. The registered signal required a negative first-row contrast and positive second-row contrast versus random, with off-task damage versus stock. Only the off-task conditions held.

## Interpretation

Removal reduced likelihood even on English and reasoning references. These small panels use specific phrasings including EOS; they do not measure general intelligence or executable accuracy. One disjoint random draw controls count and layer, not overall activity. Differences could reflect broadly important channels or sensitivity to short responses rather than independent storage of facts or languages. The two code leads are not separate issues.

No parameters were trained or freed. Direct editing starts from the original nonzero weights and can make small changes instead of erasing the channel. Keep the masks unchanged and test that distinct intervention against random editing and LoRA. No evidence here supports moving to a larger model.
