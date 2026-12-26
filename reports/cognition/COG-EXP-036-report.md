# The 30B coder loaded on one T4 but did not generate

Owner: [COG-EXP-036](../../docs/research/record/COG-EXP-036.md) · [Protocol](../../docs/experiments/COG-EXP-036-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-036-evidence.md)

**The IQ3_XXS conversion of stock Qwen3-Coder-30B-A3B-Instruct downloaded, verified and loaded on a single Tesla T4.** The loader placed the embedding, packed experts, remaining weights and 2,048-token KV cache on CUDA0. Sampled device usage peaked at 11.78 GiB during setup. This is neither a generation peak nor direct proof of physical residency.

The server’s reported chat template differed from the expected digest. The runner stopped before submitting any generation request. A byte mismatch alone cannot tell us whether the templates would render this message differently. Startup graphs cannot establish inference placement, speed, completion quality or coding capability. A direct-token comparison would need a separate protocol.
