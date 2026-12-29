# C execution and replay checks

Owner: [COG-EXP-070](../record/COG-EXP-070.md)

[Protocol](../../experiments/COG-EXP-070-protocol.md) · [Report](../../../reports/cognition/COG-EXP-070-report.md)

Source `1eee2bafd2facd7406a751be88fe02fc875665d2`. One attempt. All 70 digests matched. Both processes restored the [verified C endpoint](COG-EXP-069-evidence.md), checked selected and frozen weights before and after generation, and used the prescribed inputs. Confirmed release before deadline, no sessions or assignments. Split 498 private stream records into 258 and 240 without altering bytes. Verified private hashes, decoded every MBPP token list independently, and reproduced both receipts byte for byte by separate isolated Wasmtime 51.0.0 grading. No native execution.

- [MBPP](../../../reports/cognition/COG-EXP-070-c-mbpp.json) SHA-256 `01de3b3dc8705b9f7a993ba6f6bb073e2d8e304f7bfec7651f0ce4cb31f0e32a`.
- [Other panels](../../../reports/cognition/COG-EXP-070-c-code.json) SHA-256 `38f0f6039657f1f28d8cc8c3454405ba152f37e74c2fc22b93ba15f391d91127`.

Compared ordered IDs, repair keys, input digests, maintenance styles and prompt digests against the stock, [A MBPP](COG-EXP-064-evidence.md), [A code](COG-EXP-065-evidence.md) and [B](COG-EXP-067-evidence.md) controls without rerunning them. Comparing A to C located the sole MBPP token difference at ID 160 (243 versus 249 tokens). All 256 MBPP verdict categories matched. Every HumanEval, repair and maintenance response text hash matched A.
