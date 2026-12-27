# User-stopped cumulative search

Owner: [COG-EXP-060](../../docs/research/record/COG-EXP-060.md)

## Observations at interruption, not a final search result

On 27 December 2026 from 7:20:26 AM through release at 12:13:37 PM CST, one Tesla T4 ran the FP32 search (seed 42, PyTorch 2.14.1+cu130, CUDA 13.0). The calibrated screen differed from greedy generation at 282 positions before deletion. Screening alone was insufficient: seven of 16 completed rounds retained changes and nine rolled back after normal generation. The completed boundaries logged 4,817 trials.

Round 1 retained 262,144 zeros. The last accepted update, round 15, brought the total to 273,802 (0.05542% of the model, 0.08726% of the MLP search space). Round 16 rejected 5,232 provisional zeros and archived the identical previous mask. Accepted rounds required equality across 120 development completions including all 12,067 tokens, preserving the stock 49/120 verdicts by identity. This is not an independent benchmark improvement, a maximum, or a physically smaller model.

The user stopped the run after round 17 screening. Exclude its 1,646 provisional zeros. No final worker result, complete trial-level rejection counts, final trace receipt or peak allocation is available. No test inference. See [checkpoint verification](../../docs/research/evidence/COG-EXP-060-evidence.md).
