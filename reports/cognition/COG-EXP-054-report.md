# Global selection spared coding relative to matched random removal, but missed both retention thresholds

Owner: [COG-EXP-054](../../docs/research/record/COG-EXP-054.md)

**Selected removal was less damaging than layer-matched random removal on 10 of 12 coding issues.** It still raised mean coding loss above stock, and both English and reasoning losses were higher than under random removal. The registered joint criterion failed. These are teacher-forced reference losses on reused development probes, not solutions to new tasks. No training occurred.

## What changed

Of 116,736 channels, 44,023 met the sensitivity screens with positive utility. The 1,080 highest-ranked included only 100 of the earlier 052 selections. **778 of 1,080 (72.0%) were in the last three layers**, compared with 135 under the old fixed quota. Blocks 9 and 12 had none (zero based). The random control used the same count in each layer. [All indices and individual losses](COG-EXP-054-paired.json).

| Reference group | Stock | Selected removed | Random removed | Selected − stock | Random − stock | Selected − random |
|---|---:|---:|---:|---:|---:|---:|
| Code (12 issues, two leads) | 0.67935 | 0.68819 | 0.72175 | +0.00885 | +0.04240 | −0.03356 |
| Translation and facts (9) | 1.73051 | 2.52597 | 1.79751 | +0.79546 | +0.06700 | +0.72845 |
| Portuguese (3) | 0.37912 | 2.26243 | 0.45947 | +1.88330 | +0.08035 | +1.80295 |
| Japanese (3) | 1.45054 | 1.58679 | 1.48937 | +0.13625 | +0.03883 | +0.09742 |
| Facts (3) | 3.36187 | 3.72869 | 3.44370 | +0.36682 | +0.08182 | +0.28499 |
| English (6) | 1.77094 | 1.83652 | 1.60151 | +0.06558 | −0.16942 | +0.23500 |
| Reasoning (6) | 1.83783 | 1.79855 | 1.73243 | −0.03929 | −0.10540 | +0.06612 |

Lower mean assistant NLL is better. Averaging paired leads per issue, selected removal was better/tied/worse **10/0/2** versus random but **3/0/9** versus stock. Random was **1/0/11** against stock. Reasoning reference likelihood improved relative to stock in both arms; this does not establish a reasoning gain. Portuguese accounted for most of the pooled off-task difference.

## Why the comparator matters

In [052](COG-EXP-052-report.md), selected minus random coding loss was +0.02486, versus −0.03356 here. Relative to the identical stock measurements, selected damage fell from +0.02168 to +0.00885, but the random control also changed from −0.00318 to +0.04240. Most of the contrast reversal came from a more damaging control. Relative to **stock**, both selected masks still worsened nine coding issues. Do not attribute the reversal solely to improved targeting or to any single design change.

Keep both designs and their controls frozen for direct updates. This screen cannot establish a training advantage. In particular, the short English and reasoning probes are phrasing-sensitive, neither random control matches activity, and these are not independent validation data for the revised selector.
