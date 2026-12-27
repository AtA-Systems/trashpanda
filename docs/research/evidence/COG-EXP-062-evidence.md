# Scalar training checkpoint verification

Owner: [COG-EXP-062](../record/COG-EXP-062.md)

[Protocol](../../experiments/COG-EXP-062-protocol.md) · [Report](../../../reports/cognition/COG-EXP-062-report.md) · [Receipt](../../../reports/cognition/COG-EXP-062-scalar.json)

Source `e487b58`. Single attempt. The noninteractive storage probe passed; post-release session and usage checks found no assignment. All 54 source/input hashes matched. At each of 26 boundaries the worker audited physical writes and restored the pristine digest in scratch. All 104 private parts (97,174,536 bytes) matched their storage recovery hashes, component, study and generation. Independent post-release reconstruction matched every recorded optimizer fingerprint, history prefix and summary. The portable verifier reproduced the worker mapping. An additional digest check initially invoked a Python environment without PyTorch, then succeeded in the project environment without repeating training.

- Public receipt SHA-256: `f990d634de1bf4c2d037389db23685ffb8fcd10d8061cb8922f60340b24c3f0d`.
- Step 26,614 structured state: `dcf54de42d5beb1d9f6ec7fed0b458664e316b7aab680bcadcbd4b1d5a25fcf4`.
- Ascending selected FP32 bytes: `b1cf915ef7dff2aab3254797a46a3bd5d4584086db125587285d042690b6e264`.

The receipt permits digest and metric comparisons; exact restoration needs the retained mask and checkpoint parts.
