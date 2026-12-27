# MBPP stock trace audit

Owner: [COG-EXP-058](../record/COG-EXP-058.md)

[Protocol](../../experiments/COG-EXP-058-protocol.md) · [Report](../../../reports/cognition/COG-EXP-058-report.md) · [Receipt](../../../reports/cognition/COG-EXP-058-stock.json)

Source `b656efa`, 26 December 2026, 9:21:33–9:25:28 PM CST through grading. One attempt, one Tesla T4, seed 42, PyTorch 2.14.1+cu130, CUDA 13.0 and Transformers 4.57.6. Controller terminated the session before grading. Independently confirmed no sessions and zero assignments.

Checked stock fingerprint, prompt hash, templated token digest and 122-record stream (header, 120 answers in source order, timing). All decoded strings matched the local pinned tokenizer. Grading used PyArrow 27.0.0 and Wasmtime 51.0.0 with repeated isolated execution for extracted programs. Independent controller replay reproduced the sanitized receipt byte for byte, SHA-256 `61b66ee8834c2d2206348b31218fead789f133962fe91b5bf36472b1c4f15315`. The private trace digest and per-task token and source hashes are in that receipt. No model outputs or benchmark text are published.
