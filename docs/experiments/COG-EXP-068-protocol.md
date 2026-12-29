# C matched pass from stock at the reclaimed positions

Owner: [COG-EXP-068](../research/record/COG-EXP-068.md)

## Fixed treatment

C is the third cell in the [066 matched design](COG-EXP-066-protocol.md), not a continuation. Start from pristine pinned FP32 Qwen2.5-Coder-0.5B-Instruct. Select the [original 061 mask](COG-EXP-061-protocol.md) with ascending int64 digest `5bdad8ebb25728fde96462a65ec4b33c7e6962edbdc0646fbc5f639fccc6bcbf`. Read and check the original 273,802 selected values across 72 matrices (FP32 SHA-256 `be2227c288aab4f58879ac7aadc43e20472286728c7d913e3b0c7c0de2cdd3be`). The runner temporarily zeros them for the integrity audit and restores them before creating the editor or taking a training step. Require identical pristine and initialized first-example losses, including after hooking and on the first backward. No adapter. Freeze the remaining 493,758,966 parameters.

Inherit the [062 recipe](COG-EXP-062-protocol.md) and 066 storage and verification procedure without inheriting earlier deadlines. Same 26,614 distinct examples, 4,817,883 supervised tokens, order, seed 42, deterministic FP32, TF32 off, AdamW 1e-5, decay 0.01, clip 1. No evaluation, additional exposure or checkpoint selection. Require physical and frozen audits, nonzero participation per matrix, selected digest different from original and exact four-part recovery at all 26 boundaries. The inherited receipt field `changed` measures nonzero values, not stock differences. Training means are not capability scores.

## Replay and budget

Call [the original B/C/D runner](../../scripts/ms8_train66.py) as `run(directory, checkpoint, "c", mask_folder)` with a fresh directory and the same 060 round-16 parts. Save result.json and after release run `OMP_NUM_THREADS=1 python -m scripts.ms8_train66 c DIRECTORY --mask MASK_FOLDER`. Independently check source pins, all 104 durable parts, history prefixes, fingerprints and release.

One fresh Tesla T4 under the shared 46,800-second ledger. No concurrent session, require previous publication and successful noninteractive storage probe. At least four hours remaining to start; cap the allocation at the lesser of 15,300 seconds or remaining budget including a 600-second release reserve. On failure preserve and report without partial endpoint or retry. After successful publication separately register the four execution panels for C versus A and stock.
