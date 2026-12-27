# Fixed-mask qualification and paired MBPP execution

Owner: [COG-EXP-061](../../docs/research/record/COG-EXP-061.md)

## Independent qualification

On 27 December 2026 a fresh FP32 Qwen2.5-Coder-0.5B-Instruct on one Tesla T4 with seed 42 and 273,802 physical zeros matched all 120 [058 stock development answers](COG-EXP-058-report.md) and all 12,067 tokens. Both passed 49/120 (40.83%); the qualified model also reproduced the 56 assertion failures, 13 runtime failures, one format failure and one timeout. One answer reached the cap.

Loading and checks took 37.76 seconds, generation 138.34 seconds, peak allocated memory 2,188,797,952 bytes. Released at 12:23:30 PM CST. This verifies restoration on the selection panel, not generalization.
