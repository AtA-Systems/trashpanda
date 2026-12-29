# Full-pass checkpoint audit

Owner: [COG-EXP-056](../record/COG-EXP-056.md)

[Protocol](../../experiments/COG-EXP-056-protocol.md) · [Report](../../../reports/cognition/COG-EXP-056-report.md) · [Receipt](../../../reports/cognition/COG-EXP-056-refined.json)

Source `02c92ad`, 26 December 2026, 2:47:52–6:21:12 PM CST through release. One Tesla T4, seed 42, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. The noninteractive storage probe passed. One attempt, no restart. Release confirmed with no sessions and zero assignments.

The worker matched stock and zero-edit loss on example one (0.3068524003). At each of 26 boundaries it checked physical writes and the restored stock fingerprint after substituting original values at the selected coordinates. It reloaded the four retrieved parts and matched the structured state digest.

After release we checked source hashes and all 104 archived parts (917,493,256 bytes) against independent storage receipts by study, step, component and SHA-256. CPU reconstruction matched each logged state fingerprint, the ordered loss prefixes and block means. The final state digest including optimizer state is `0cf49e549ee34c4192a6c484a64f2875da1c3d72bbb5f347b5c3619b7349185c`. The receipt contains hashes and counts, not checkpoint payloads or private storage information.
