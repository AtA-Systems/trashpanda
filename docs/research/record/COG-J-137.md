# Journal 137 · Check expert placement before benchmarking the 30B coder

[COG-J-137 · Journal](../journal.md) · 26 December 2026 · COG-RQ-003

**Decision:** Register the [30B placement pilot](COG-EXP-034.md) before allocating a T4. The active parameter count says little about total storage. Inspect embeddings, packed experts and key/value cache as well as layer offload. Do not infer physical residency from scheduler assignments alone or engineering ability from a short completion.
