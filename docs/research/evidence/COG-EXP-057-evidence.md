# Three-way coding execution evidence

Owner: [COG-EXP-057](../record/COG-EXP-057.md)

[Protocol](../../experiments/COG-EXP-057-protocol.md) · [Report](../../../reports/cognition/COG-EXP-057-report.md)

## Stock

[Receipt](../../../reports/cognition/COG-EXP-057-stock.json), SHA-256 `b65b3763df4bb516504f26b96bb5bd3c30b84f3a12ea26ff616ee5f4675a26ad`. Source `1394683`, 26 December 2026, 6:29:48–6:31:23 PM CST through grading. One attempt, one Tesla T4, seed 42, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6, bitsandbytes 0.49.2. Controller confirmed termination and zero assignments before grading; independently confirmed no active sessions or assignments.

Stock fingerprint matched, zero changed values across all 66 slices. The 24 ordered single-function answers were graded twice per applicable suite in WASI; a separate controller replay reproduced the receipt byte for byte. The top-level input hash covers these 24 prompts. Header plan hashes and caps refer to the [051 FP32 panels](../../../reports/cognition/COG-EXP-051-fp32.json), reused by pinned receipt rather than regenerated. Single-function cap: 768.
