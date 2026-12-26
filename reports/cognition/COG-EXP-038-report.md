# Two passes and a shared-timer bug on the 30B coder

Owner: [COG-EXP-038](../../docs/research/record/COG-EXP-038.md) · [Protocol](../../docs/experiments/COG-EXP-038-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-038-evidence.md)

**Stock Qwen3-Coder-30B-A3B-Instruct IQ3_XXS passed two of three original Python tasks on one T4.** All reached EOS before the cap. No repair was offered.

| Function | Input / generated tokens | Prompt s | Prediction s | Wall s | Decode tokens/s | WASI |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `bill_pages` | 51 / 58 | 88.161 | 19.796 | 107.970 | 2.88 | Pass |
| `live_flags` | 54 / 87 | 0.159 | 1.482 | 1.645 | 58.05 | Pass |
| `retry_at` | 64 / 107 | 0.199 | 1.785 | 1.987 | 59.38 | Assertion |

Page rounding worked even for a file one byte beyond 2⁶⁰ bytes. Repeated enables preserved position and reactivation moved a name to the end. But throttling used one timestamp for all keys. In the hidden test, accepting key A at second zero incorrectly blocked the first event for key B at the same second. The code implemented a delay, but applied it at the wrong scope.

Server startup took 174.29 seconds before these requests. Sampled device use peaked at 11.80 GiB. Decode rates use the runtime’s intervals after the first token, not end-to-end throughput. All prompt cache counts were zero. Later calls were much faster, but different prompts and lengths prevent isolating a warm-up effect. These short examples establish neither a benchmark score nor a rate for repository-scale tasks.
