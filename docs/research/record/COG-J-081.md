# Journal 081 · Allow additional time only for unfinished 10M models

[COG-J-081 · Journal](../journal.md) · 2026-12-24 · COG-RQ-025

**Decision:** Authorize up to **12 additional T4-hours** if needed to finish [S2C](COG-EXP-020S2C.md). Keep the original six-hour deadline and its [recovery decision](COG-J-080.md) intact. The two allowances total at most 18 hours of continuation on one T4, not 18 hours per model. This is not a new allocation or a requirement to spend the allowance.

Verify and record the original window before any extension. Only unfinished trajectories may continue. Carry forward the best checkpoint, latest verified state, optimizer, validation history, learning rate and patience without resetting them. Preserve concurrent execution and the [existing convergence rule](../../experiments/COG-EXP-020S2C-protocol.md#adaptive-rule). End each trajectory when confirmed, and release the GPU when all finish or the allowance expires. If used, the additional window has one nonrenewable 43,200-second ceiling from allocation request through teardown, including failed attempts, recovery and transfers. Report unfinished models as such.

Only the original automatic 10M streams are in scope. No 100M or 1B training.
