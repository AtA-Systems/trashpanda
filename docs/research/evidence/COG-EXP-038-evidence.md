# Three consecutive coding requests

Owner: [COG-EXP-038](../record/COG-EXP-038.md) · [Protocol](../../experiments/COG-EXP-038-protocol.md) · [Report](../../../reports/cognition/COG-EXP-038-report.md)

26 December 2026, 02:44:31–02:52:02 UTC, source `4fce69a3849da852b4a9edbe37a9fbf4af97090d`, one Tesla T4, driver 580.82.07. Seed 42, no retry. Verified pinned asset metadata, server arguments and all input IDs against the frozen panel, independently reproduced using the pinned tokenizer before registration. Reparsed CUDA0 placement and scheduler assignments for the full log and detailed first request. Confirmed 579 weights, 144 packed expert tensors, 192 MiB KV, 3,666 first-request nodes and 23,829 observed nodes overall. Later requests did not require distinct complete graph traces. No physical copy trace. Recomputed peaks from 1,522 samples. Controller exit 0, no active assignments or sessions before grading.

The [sanitized receipt](../../../reports/cognition/COG-EXP-038-receipt.json) records worker status before grading, controller verdicts, timing, response and extracted-source hashes, private report and log digests. Checked uncached timing, lengths, stops and sample coverage per turn. Repeated isolated WASI grading from the private responses agreed on all three functions. Inspected the failing implementation without native execution. No generated code published.
