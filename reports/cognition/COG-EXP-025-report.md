# Training a middle-layer arithmetic adapter on a T4

Owner: [COG-EXP-025](../../docs/research/record/COG-EXP-025.md)

## Recovery pilot

**The restart matched uninterrupted training exactly at updates 8 and 16.** Both comparisons covered all 290 tensors and the surrounding state, including optimizer, scaler and random generators. This passes the [registered recovery gate](../../docs/experiments/COG-EXP-025-protocol.md) for a fresh 64-update fit. It does not show improved arithmetic accuracy or recovery on a different software stack.

On 25 December 2026, 12:51–12:57 UTC, the pilot used one Tesla T4 for three successive processes. Training updated 368,640 adapter parameters in the frozen Instruct model. The first process stopped deliberately, the second resumed from durable storage, and the third ran the uninterrupted comparison. No unplanned restart occurred.

| Process | Updates | Elapsed seconds including load and checkpointing | Peak allocated bytes |
| --- | --- | --- | --- |
| Interrupted | 1–8 | 138.36 | 8,244,977,664 |
| Resumed | 9–16 | 87.84 | 8,247,078,912 |
| Reference | 1–16 | 94.46 | 8,251,003,392 |

Total elapsed through verification was 374.17 seconds against a 45-minute limit. The displayed balance moved from 764.05 to 764.03 compute units; this is not an itemized cost. The runtime was released. [Checkpoint receipts and environment](../../docs/research/evidence/COG-EXP-025-evidence.md) document the equality checks.
