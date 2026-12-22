# Journal 049 · Separate training duration from learning-rate schedule

[COG-J-049 · Journal](../journal.md) · 2026-12-21 · COG-RQ-019

**Question.** Did [MS5C.1](COG-J-048.md) just stop too early? Compare 200k updates under two schedules with the same 50k prefix and no change to practice.

**Evidence.** [MS5C.2](../../../reports/cognition/ms5c2.md) found 1,421/1,728 comparison pairs correct at 50k. Fixed rate reached 1,440 at 200k, losing 29 pairs on one start. Cosine decay reached 1,528, improving all three starts over both controls. Most net gains against fixed came from abstaining on absent evidence. Late validation varied less but no fit passed the stability rule. Validation selection narrowed the difference between arms to 27 pairs.

**Decision.** Use decay as the stronger tested 200k baseline for discussion. Do not infer that longer fixed training reliably solves reading or that decay guarantees convergence. Leave the architecture and the original reading requirements unchanged. These supplied-field diagnostics omit single-assertion reversals and language routes. Do not promote a reader or train reasoning. Preserve the swap reservations. Any next proposal needs a defensible fresh qualification design.
