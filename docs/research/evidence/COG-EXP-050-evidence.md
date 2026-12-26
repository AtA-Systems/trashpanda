# Matched curriculum execution evidence

Owner: [COG-EXP-050](../record/COG-EXP-050.md) · [Protocol](../../experiments/COG-EXP-050-protocol.md) · [Report](../../../reports/cognition/COG-EXP-050-report.md)

## Repeated LoRA

[Receipt](../../../reports/cognition/COG-EXP-050-lora-repeat.json). Source `4bdaac9`, one T4, seed 42, first attempt on 26 December 2026, 9:17:15–10:23:41 AM CST through controller replay. Verified pinned 042 LoRA step 256. Load 345.24 s. Two monitoring connections dropped, but the original worker continued uninterrupted. No new session or retry. Confirmed termination and zero assignments. All 50 stream records validated and both isolated grades reproduced independently, including the private digest, 48 prompt identities and 046 input token fingerprint. Full outcomes: 20 format, 18 assertion and 10 runtime failures. Reused the 049 receipt without inference. `python -m scripts.ms8_curriculum_compare lora` found no discordant pairs. Inspected the first diverse public-only success in both arms.
