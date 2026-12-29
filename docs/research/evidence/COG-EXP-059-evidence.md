# Cumulative search startup failure

Owner: [COG-EXP-059](../record/COG-EXP-059.md)

[Protocol](../../experiments/COG-EXP-059-protocol.md) · [Report](../../../reports/cognition/COG-EXP-059-report.md)

Source `d69ab34`, 26 December 2026, 9:34:39–9:34:51 PM CST from controller start through release. One T4 requested, Colab CLI 0.8.1. Accelerator identity, CUDA versions and model runtime were not measured. Seed 42 was specified but not used.

The storage probe passed and the controller observed zero assignments before allocation. Session creation returned READY. The controller matched the requested name in the session list but passed the corresponding endpoint to `colab status -s`, which returned “not found” and exit code 1. CLI help specifies a session name for both status and SSH. The failed status call preceded SSH and worker execution. Cleanup terminated the owned endpoint. The release receipt, independent session listing and usage check confirmed no active sessions and zero assignments.

All 54 archived source and input digests matched the allocation ledger. There was no worker stream, generation directory, mask part or result file. The ledger, error log and release records remain private. No second attempt.
