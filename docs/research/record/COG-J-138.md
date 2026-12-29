# Journal 138 · Separate GPU discovery failure from model fit

[COG-J-138 · Journal](../journal.md) · 26 December 2026 · COG-RQ-003

**Decision:** Defer the [30B pilot](COG-EXP-034.md) after the [worker query failed](../evidence/COG-EXP-034-evidence.md). Do not retry unchanged or relax GPU placement checks. A separately registered follow-up should test driver-library visibility under the same unprivileged account before downloading weights.
