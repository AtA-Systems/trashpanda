# S2C · Attempt and recovery evidence

Owner: [COG-EXP-020S2C](../record/COG-EXP-020S2C.md)

[Protocol](../../experiments/COG-EXP-020S2C-protocol.md) · [First stop](../../../reports/cognition/COG-EXP-020S2C-report.md) · [Recovery decision](../record/COG-J-080.md)

Worker `1fadfe48e61944a3dc3d53f5c896dca7a3e4f95b`. On the controller, rehash each latest and best file against the private save receipt. Load each latest with `restore_continuation` in `scripts/converge_ms6_s2.py`, binding its original [step-610 parent](COG-EXP-020S2-evidence-amendment-05.md), trajectory, stream hashes, validation history, policy and cyclic cursor. Check model finiteness, learning rates and AdamW steps. All twelve restored successfully. No claim of identical next-update arithmetic on a replacement device.

| Component | Language | Seed 11 | Seed 23 | Seed 47 |
| --- | --- | ---: | ---: | ---: |
| Reader | English | 860 | 735 | 735 |
| Writer | English | 860 | 860 | 735 |
| Reader | Spanish | 735 | 735 | 735 |
| Writer | Spanish | 860 | 860 | 860 |

Spanish writer 23 was verified from the durable controller copy, not a Drive receipt at step 860. For each trajectory supply `KEY.resume.pt` and `KEY.resume.sha256` to the original worker. These are private model states; the public table reports recovery steps, not model files.
