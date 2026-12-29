# Replaying the constrained channel screen

Owner: [COG-EXP-054](../record/COG-EXP-054.md)

[Protocol](../../experiments/COG-EXP-054-protocol.md) · [Receipt](../../../reports/cognition/COG-EXP-054-paired.json) · [Report](../../../reports/cognition/COG-EXP-054-report.md)

Source `eb0f4b4`, 26 December 2026, 1:21–1:23 PM CST. One Tesla T4, seed 42, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. First attempt, 29.81 s load, 63.95 s total worker, 3.05 GiB peak allocated. Controller confirmed termination, no sessions and zero active assignments before local verification.

The 11-record, 7,489,026-byte private stream produced a byte-identical CPU replay. An independent NumPy percentile and stable ranking calculation on the six two-view tensors reproduced eligibility and all indices, including disjoint per-layer sampling using Python Random(42). Both 45-value rollbacks matched stock exactly, as did the stock vector against 052. Verified the private digest, individual loss arrays, paired issue signs and prior selection overlap. No channel list was changed after scoring.
