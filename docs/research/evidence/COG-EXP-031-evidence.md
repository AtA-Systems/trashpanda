# Larger maintenance deployment evidence

Owner: [COG-EXP-031](../record/COG-EXP-031.md) · [Protocol](../../experiments/COG-EXP-031-protocol.md)

## C14 attempt 1 — interrupted weight transfer

25 December 2026, 19:04:04–19:08:16 UTC, source `40893bd23dd8edc2c8a748e63ead1178893e8e54`. One Tesla T4, stock pinned Coder Instruct 14B, seed 42 requested. In `ms8_nf4.assemble_nf4`, `from_pretrained` failed during the Hugging Face Hub HTTP download, before a deployment header or generation. The worker was alive with 26,037 MiB in the model cache at 19:07:58 UTC. The terminal error, not idle GPU utilization during download, established failure:

```text
requests.exceptions.ChunkedEncodingError: ('Connection broken: IncompleteRead(4559139761 bytes read, 395707583 more expected)', IncompleteRead(4559139761 bytes read, 395707583 more expected))
```

Controller exit 1. Termination confirmed with zero assignments and an independent empty session listing. Verified empty output (0 bytes, SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`) and private stderr SHA-256 `629ee983010282d5268f25264d44f43ad373b0ac6ac94e2b4923bdf2e21435b3`. No checkpoint, predictions or score. A fresh transfer is eligible after backoff without changing the arm deadline of 20:34:04 UTC.
