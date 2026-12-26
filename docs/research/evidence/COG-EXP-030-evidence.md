# Paired maintenance receipts

Owner: [COG-EXP-030](../record/COG-EXP-030.md)

[Replay and grading protocol](../../experiments/COG-EXP-030-protocol.md). Seed 42. Each sanitized receipt includes environment, prompt and response digests, per-attempt verdicts, token counts, timing and peak allocation. Raw transcripts are private. Recount with `python -m scripts.ms8_repair --score FILE`. UTC on 25 December 2026.

| Model | Source | Window | Receipt SHA-256 | Private SHA-256 |
| --- | --- | --- | --- | --- |
| [C7](../../../reports/cognition/COG-EXP-030-C7.jsonl) | `ead3ec2` | 18:19–18:28 | `ced7ee44153fbae9352e74eb500c4a225c70d4bf42413cca940718b8150ca84a` | `1aa560ccda110be6fd72060c713bfbfe3c0c853059cf9c94d55a3869f191110b` |
| [III](../../../reports/cognition/COG-EXP-030-III.jsonl) | `a3043aa` | 18:38–18:44 | `ec48d663b7b0467be6445fa3d7711db3a9c34fd0bf11c8e9adb85fa2ab3432f3` | `55fa73aef1184a14d2b01417378d97967e62e01479da444c86a1ea20bf4d9306` |
| [TIT](../../../reports/cognition/COG-EXP-030-TIT.jsonl) | `3a4d6fd` | 18:48–18:56 | `220c052344bbee98cc858196e8e77c0a0c7f8cb0c29ef404cb579dcab2ea3acf` | `989d66742987ff39f23d4347d03fe28090370d5f28ed571d0f423a48620908e2` |

All three runs completed without recovery. Independent WASI regrading reproduced all three sanitized receipts byte for byte. The III row originally contained an extra zero before its hashes; removed at closure without changing either digest.
