# D execution, replay and matched comparisons

Owner: [COG-EXP-072](../record/COG-EXP-072.md)

[Protocol](../../experiments/COG-EXP-072-protocol.md) · [Report](../../../reports/cognition/COG-EXP-072-report.md)

One attempt at `ff4f7f3f2befa9e81b93a0ed6e6810257ef98dca`. All 70 source/input digests matched. Both processes restored [071](COG-EXP-071-evidence.md), checked selected and frozen weights before and after generation, and used the prescribed inputs. Confirmed timely release and zero active sessions and assignments. The 258 and 240 private records concatenate exactly to the original stream. Checked private digests, independently decoded all MBPP tokens and reproduced both receipts byte for byte in separate Wasmtime 51.0.0 replays. Invalid escape warnings did not change the replay. No native execution of generated answers.

- [MBPP](../../../reports/cognition/COG-EXP-072-d-mbpp.json) SHA-256 `7fb4b97eb3faa520167797a77cd024e2b1f74ad29b9e2ae68c8fdcf4e9c24336`.
- [Other panels](../../../reports/cognition/COG-EXP-072-d-code.json) SHA-256 `e1842d55b1cf9d8b0f2f3b98f4da7464d32716afe9ec6ecd111324e45dbb8264`.

Matched ordered IDs, input hashes, repair keys and maintenance issue/style/prompt hashes with prior stock, A, B and C receipts. For each panel independently formed sets of passing IDs. The intersection of trained pass sets minus stock gives common gains; stock minus their union gives common losses. Compared output hashes separately. B-only versus D-only IDs:

| Panel | B only | D only |
|---|---|---|
| MBPP | 56, 70, 240, 295, 397, 428, 452 | 11, 167 |
| HumanEval | 5, 40, 63, 88, 89, 106, 120, 124, 146 | 144 |

Exploratory magnitude check: for each of `c` and `d`, use [mask and layout](../../../scripts/ms8_train66.py) in projection order. Gather row-major original BF16 values at the local indices modulo 4,358,144 and cast to FP32. Verify the ordered bytes against each registered original digest before taking the square root of the float64 mean square. This is a descriptive input comparison, not another model evaluation.
