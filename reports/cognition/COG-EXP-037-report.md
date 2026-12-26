# A 30B coder generated on one T4

Owner: [COG-EXP-037](../../docs/research/record/COG-EXP-037.md) · [Protocol](../../docs/experiments/COG-EXP-037-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-037-evidence.md)

**The IQ3_XXS conversion of stock Qwen3-Coder-30B-A3B-Instruct returned the requested five number words and stopped at EOS.** All 21 direct input IDs matched the independent reference. This did not use the server chat template or resolve its earlier mismatch. It was not a Trashpanda hybrid or a programming test.

Sampled GPU use peaked at 11.80 GiB. Loader and scheduler checks placed the weights, cache and observed prefill and decode operations on CUDA0. Without a profiler or copy trace, physical residency remains unverified. The cache was sized for 2,048 tokens but only a short request was tested.

The first request took 106.03 seconds after server startup. The runtime attributed 86.37 seconds to prompt processing and 19.66 seconds to five subsequent decoding intervals. The reported 0.25 tokens/s describes those intervals only. With no warm-up, no second request and verbose tracing, this cannot establish sustained throughput or predict a full coding benchmark budget.
