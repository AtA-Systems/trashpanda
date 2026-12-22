# W3 · One-shot confirmation of conditional lookup

Owner: [COG-EXP-019EW3](../record/COG-EXP-019EW3.md)

22 December 2026 · [Confirmation protocol](../../experiments/COG-EXP-019EW3-protocol.md) · [Confirmation report](../../../reports/cognition/COG-EXP-019EW3-confirmation.json) · [Action traces](../../../reports/cognition/COG-EXP-019EW3-confirmation.zip) · [Decision](../record/COG-J-063.md)

**All three locked checkpoints passed on the same 96 held-out combinations and eight shared bare controls.** Each core decided when local evidence sufficed, when to request information, and what to answer after the tool replied. No scripted driver selected or corrected the actions. This is an anonymous categorical test, not an English or Spanish interchange test.

| Start | Locked step | Same object | Same color | Absent | Shared bare | C only, by non-bare family |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 18001 | 85,000 | 32/32 | 32/32 | 32/32 | 8/8 | 32/32, 32/32, 32/32 |
| 18002 | 155,000 | 32/32 | 32/32 | 32/32 | 8/8 | 32/32, 32/32, 32/32 |
| 18003 | 50,000 | 32/32 | 32/32 | 32/32 | 8/8 | 32/32, 32/32, 32/32 |

The rule required at least 31/32 separately in each non-bare family, including the C exclusion tests separately, and all eight bare groups **in every start**. A component passed only if all aliases, edits, layouts and source versions passed. Common successes were 32, 32, 32 and 8. C is a subset, not additional trials.

Per start, all **1,737,120** requests were correct. The core finished 131,072 immediately and dispatched exactly 1,606,048 required lookups with the correct key. There were 1,524,096 hits (including wrong-key replies) and 81,952 misses. No invalid actions, second lookups or nonfinite predictions occurred. Each start used 3,343,168 logical core calls and 3,475,456 physical lanes including padded and inactive turns. Initial loss was recorded as zero at the chosen precision; this is not a probability guarantee.

## Limits and provenance

Combinations are separated by unordered object-color sets and room anchor after removing object names and record order. Underlying triples can recur. Bare controls were shared and the query key could be copied. Repeated versions are not independent trials; these are exhaustive counts for this fixed panel. They do not estimate performance on ordinary language, unseen tools or arbitrary argument construction. Confirmation does not reverse 18003's late instability or the failed [E.2 language gate](../../../reports/cognition/ms5e2-language.md).

The [training report](../../../reports/cognition/COG-EXP-019EW3-report.md) and [selection receipt](../../../reports/cognition/ms5ew3.json) describe the earlier phase, when confirmation was sealed. Before release, the controller checked all 41 training archives, replayed selection and matched all three selected weight hashes. It marked the panel spent once. The worker verified the frozen input and runtime, used the unchanged W3 actual-path evaluator and matched all weight hashes before and after evaluation. No updates, replacement starts, retries or recovery. The panel is now spent.

## Cost and execution

One Tesla T4 (15,637,086,208 bytes) from 12:54:31 PM to 12:56:36 PM Chicago time (CST), 125.314 s of 600 s including setup, checked download and verified release. Active assignments returned to zero. Immediate balance readings were 790.67 compute units before and after, not a billing audit. PyTorch 2.14.1+cu130, CUDA 13.0, Python 3.13.18, NumPy 2.4.6, deterministic FP32 math attention, TF32 off, width 1,024, 294,008 parameters per core.

The three streams evaluated 5,211,360 requests in 95.320 s, about 54,672 requests/s aggregate. Common event overlap was 93.029 s over a 93.619 s span. Overlap measures work in flight, not simultaneous kernel execution. Peak PyTorch allocation was 471,430,144 bytes.

## Offline verification

From the repository root in the project Python environment:

```sh
PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m scripts.ms5ew3_confirm verify \
  reports/cognition/COG-EXP-019EW3-confirmation.zip \
  reports/cognition/COG-EXP-019EW3-confirmation.json
```

The [verifier](../../../scripts/ms5ew3_confirm.py) rebuilds the anonymous table, matches all four tensor digests and checks every stored 39-byte action trace against the expected decisions, replies, costs and answers. It recomputes group masks and the decision without invoking a model or opening the original sealed file. It does not remeasure hardware, timing or losses. The archive contains the worker record and three transposed byte matrices, not weights. [Tests](../../../tests/test_ms5ew3_confirm.py) check per-start thresholds, selection and drift rejection.

| Artifact | SHA-256 |
| --- | --- |
| Execution lock | `32043d414a2d6c274c109058d3cf8e056d15757697b920b181b82acf52f59186` |
| Transferred package | `71845f09d6d7dc8d68fec1d4247aff6c35f018f295b556666da7931e0011861b` |
| Trace archive | `e24f39ae28af3d5f44291b1bc12c0bfcba78cde6c25be1700fe871765a644207` |
| Confirmation report | `6da31ca48e49e4ebdd4d35d32f593025715919bc6144cf159d3bcd2b69af199b` |
