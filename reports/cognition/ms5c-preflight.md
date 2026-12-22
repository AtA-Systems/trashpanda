# MS5C.0 · The frozen language components preserve contradictory evidence

**21 December 2026 · COG-RQ-019 · Passed.** [Protocol](../../docs/experiments/cognition-ms5c.md) · [Counts and decoded strings](ms5c-preflight.json) · [Decision 047](../../docs/research/record/COG-J-047.md).

Each of the six MS5B.2B selected encoders preserved all 64 matched pairs of contradictory and mutually supporting assertions, including the exact query. Direct lookup over those predictions returned the intended conflict status or name on all pairs. Each of the six original decoders expressed all 34 names, the missing status and the conflict status exactly when supplied the corresponding meaning. No trained reader was called. These results establish a prerequisite, not conflict detection by a learned core.

| Start | Joint EN / ES (of 64 pairs) | Lookup EN / ES (of 64 pairs) | Decoded EN / ES (of 36) |
|---|---:|---:|---:|
| 18001 | 64 / 64 | 64 / 64 | 36 / 36 |
| 18002 | 64 / 64 | 64 / 64 | 36 / 36 |
| 18003 | 64 / 64 | 64 / 64 | 36 / 36 |

These are 64 distinct assignments read in both languages at three starts. Both sides use the same names, question, unrelated fact, word counts and predicate order. One comparison reverses its arguments, changing a contradiction into a consistent inverse paraphrase. The pattern of repeated arguments differs; a future learned reader needs other examples to rule out this shortcut. The probe is spent. The separately reserved MS5C validation and confirmation inputs were structurally checked but never scored.

## Verification and cost

One local CPU run on an Intel Core i9-10900KF, two Torch threads, Python 3.12.3, Torch 2.15.0+cpu, tokenizers 0.23.3. Runner 6.98 seconds, 120-second cap. No training, accelerator, external runtime, retry or recovery. All input hashes and unchanged component fingerprints checked. Counts reproduced from retained grids; per-start digests in the JSON. Parent `872b000` plus the following SHA-256 pins recorded before inference:

```text
a5e101b96bd125c486cd0173eef9d9035934042b21fe6b1afdf053c318ec495c  scripts/ms5c_preflight.py
2d737f941434475dfc63ad14c26f8fc55651b8d82075e6919cd82ed44bab6225  scripts/ms5c_worlds.py
f23e1d9bd91ea333be8c9b289560bf053e047837dcd23dba5ae9ef76151d9aa7  docs/experiments/cognition-ms5c.md
```

Run the [protocol's structural tests](../../docs/experiments/cognition-ms5c.md) without weights. Replaying inference additionally requires the original categorical parents and selected encoder states. The training-pool inventory is separate from the probe: of 561 possible unordered name pairs, 86 remained after MS5B.2B exclusions, 64 are now reserved for validation/confirmation, and none of the remaining 22 are in the original 18B training-safe pair list. Do not treat them as fresh practice data. The two-person C training pool contains 40 pairs; familiar names and individual facts can recur. See [the proposed split](../../docs/experiments/cognition-ms5c1.md).
