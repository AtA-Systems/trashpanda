# Journal 061 · Twelve concurrent inference streams on one T4

[COG-J-061 · Journal](../journal.md) · 2026-12-22 · COG-RQ-019

The [W2 engineering screen](../../../reports/cognition/ms5ew2.md) ran all three untrained starts at four widths concurrently. The twelve work windows overlapped for 42.09 of 42.67 seconds. Aggregate mixed throughput was 55,387 requests/s with 99.62% mean sampled GPU busy time. Actions matched the [CPU baseline](COG-J-060.md); logits differed by device and width. This is not a comparison against a serial GPU or an optimization of batch size.

**Keep parallel execution as a candidate; do not pool numerical configurations for scoring.** The 31.36-second snapshot-equivalent estimate warrants planning a full-workload test. No such test or fitting is authorized here. No language gate was changed. The T4 was released after 77.04 seconds.
