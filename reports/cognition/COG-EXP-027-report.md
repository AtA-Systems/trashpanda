# AIME 2024 generation stopped before the first batch completed

Owner: [COG-EXP-027](../../docs/research/record/COG-EXP-027.md)

**No score.** On 25 December 2026, 14:20–14:50 UTC, the intact Instruct model with wording A loaded in 144.11 seconds on a Tesla T4. The first five-question batch failed during attention with a CUDA out-of-memory exception. At failure PyTorch reported 12.63 GiB allocated and 1.74 GiB reserved but unallocated, with 63.81 MiB free on a 14.56 GiB device. Those are point measurements, not a peak. Fragmentation may have contributed but is not established as the sole cause.

The controller released the runtime. No completed predictions, scores, restarts or other arms. The [registered design](../../docs/experiments/COG-EXP-027-protocol.md) is deferred. A smaller batch would be a different protocol, not a transient retry. This failure says nothing about accuracy or hybrid superiority. See [failure evidence](../../docs/research/evidence/COG-EXP-027-evidence.md#iiia-attempt-1).
