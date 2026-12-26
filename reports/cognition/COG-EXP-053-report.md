# Direct updates passed the four-step engineering pilot

Owner: [COG-EXP-053](../../docs/research/record/COG-EXP-053.md)

On the FP32 0.5B coder, 2,903,027 of 2,903,040 selected original values changed after four updates. All 72 slices across 24 layers changed. Outside them, the parameter bytes were identical to stock at both final checks. No adapter or replacement branch was used. The 13 numerically unchanged selected values do not imply a missing gradient for any entire slice.

The stock, ordinary dense-gradient and zero-update editor losses on example one all equalled 0.4296686351. Maximum absolute gradient discrepancy was 0.000000775; every slice passed the registered pointwise check. Restoring the step-two optimizer and values into a fresh editor reproduced the remaining losses and the final state digest exactly. Peak allocation was 3.13 GiB; the worker took 83.55 seconds including load and checkpoint transport. [Numeric receipt](COG-EXP-053-pilot.json).

This establishes that we can change existing values without changing the rest in this configuration. It does not establish better coding, adequate training duration, retention, or superiority to random updates. Four different training examples are not a learning curve. Do not reuse the endpoint.
