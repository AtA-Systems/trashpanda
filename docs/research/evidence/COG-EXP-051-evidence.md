# Small coder baseline receipts

Owner: [COG-EXP-051](../record/COG-EXP-051.md) · [Protocol](../../experiments/COG-EXP-051-protocol.md) · [Report](../../../reports/cognition/COG-EXP-051-report.md)

## Stock FP32

[Receipt](../../../reports/cognition/COG-EXP-051-fp32.json), source `56ec7ff`, first attempt, 26 December 2026 from 12:05:18 PM through grading at 12:11 PM CST. One Tesla T4, seed 42. The tokenizer preflight used locally downloaded files from the pinned revision after the Hub client could not fetch metadata. All 164 canonical functions and 48 two-module reference answers passed the isolated fixture gate. Verified the tied model and parameter count, both token hashes, complete 215-record stream and two matching WASI grades; a fresh controller replay at 12:17 PM CST produced a byte-identical receipt. Runtime terminated and zero assignments confirmed. Stream digest, versions and per-answer hashes are in the receipt. No model-generated source is published.

## NF4 attempt 1 — benchmark transfer failure

26 December 2026, 12:19:22–12:20:14 PM CST through release checks, source `575bf97`, one T4, planned seed 42. Fetching the pinned HumanEval archive at `ms8_humaneval.items` returned `HTTP Error 503: Backend.max_conn reached` before model loading. Empty stream, no inference. Private stderr SHA-256 `fb7100fe66fe92dec9b762978ef3baf302369c0d16c10046cb67063218f8337e`. Confirmed release and zero assignments. A subsequent controller fetch verified the digest and all 164 records. Eligible transient pre-inference transfer failure; original deadline remains 1:49:22 PM CST.

## Stock NF4 attempt 2

[Receipt](../../../reports/cognition/COG-EXP-051-nf4.json), source `e09a0f5`, one T4, seed 42. After more than 90 seconds of publication backoff, ran 12:25:15–12:33 PM CST on 26 December 2026 through grading. Verified 168 NF4 projections, tied output, identical input fingerprints, 215 records and both isolated grades. Confirmed termination and zero assignments. Separate controller replay at 12:37 PM CST was byte-identical, within the original deadline. Compared pass flags by numeric task ID, inspecting the first gain and loss. No generation from attempt 1 was reused or repeated.
