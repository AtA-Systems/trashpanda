# Small coder baseline receipts

Owner: [COG-EXP-051](../record/COG-EXP-051.md) · [Protocol](../../experiments/COG-EXP-051-protocol.md) · [Report](../../../reports/cognition/COG-EXP-051-report.md)

## Stock FP32

[Receipt](../../../reports/cognition/COG-EXP-051-fp32.json), source `56ec7ff`, first attempt, 26 December 2026 from 12:05:18 PM through grading at 12:11 PM CST. One Tesla T4, seed 42. The tokenizer preflight used locally downloaded files from the pinned revision after the Hub client could not fetch metadata. All 164 canonical functions and 48 two-module reference answers passed the isolated fixture gate. Verified the tied model and parameter count, both token hashes, complete 215-record stream and two matching WASI grades; a fresh controller replay at 12:17 PM CST produced a byte-identical receipt. Runtime terminated and zero assignments confirmed. Stream digest, versions and per-answer hashes are in the receipt. No model-generated source is published.
