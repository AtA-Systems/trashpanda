# S2C · Continuation on the original 10M streams

Owner: [COG-EXP-020S2C](../../docs/research/record/COG-EXP-020S2C.md)

## First window

**24 December 2026. All 12 trajectories unfinished.** The original clock included downtime. Two T4 assignments consumed 1,184.99 and 18,223.30 seconds including release. The second used the same Tesla T4 hardware class, PyTorch 2.14.1+cu130 and CUDA 13.0. Release occurred after 21,132.17 elapsed seconds, within the 21,600-second allowance. The controller retained 46,875 updates beyond the twelve starts. The final drain discarded 480 additional updates across the twelve incomplete check intervals. No model triggered a rate reduction; all remained at 0.0003.

| Group | Latest steps (11 / 23 / 47) | Latest validation bits/byte (11 / 23 / 47) |
| --- | --- | --- |
| English readers | 4610 / 4485 / 4360 | 4.0455 / 4.0391 / 4.0747 |
| Spanish readers | 4485 / 4485 / 4485 | 3.6762 / 3.6712 / 3.7060 |
| English writers | 4485 / 4610 / 4485 | 1.9758 / 1.9885 / 1.9693 |
| Spanish writers | 4610 / 4485 / 4610 | 1.6667 / 1.6560 / 1.6615 |

These are validation measurements at different exposures, not independent test scores. [Verification](../../docs/research/evidence/COG-EXP-020S2C-evidence-amendment-01.md) · [Extension decision](../../docs/research/record/COG-J-082.md)

## First attempt · interrupted

23 December 2026, 23:16:40–23:36:25 UTC, 1,184.99 seconds including release. One Tesla T4 (15,637,086,208 bytes), PyTorch 2.14.1+cu130, CUDA 13.0. All twelve models started at step 610 on separate streams with three simultaneous GPU work slots. All retained scores improved; no learning rate had changed from 0.0003. **None converged.**

The controller stopped while publishing Spanish writer 23 at step 860 to Drive. The specific underlying API failure was not retained. The GPU was released. There were 17 successful Drive acknowledgements and 18 independently verified controller checkpoints across the run, counting intermediate generations. Six latest states were at 735 and six at 860. Retained progress totals 2,250 additional updates. Progress logs show at least 1,100 further updates not retained, including work awaiting transfer; these must be repeated and are not counted as distinct progress.

[Recovery evidence](../../docs/research/evidence/COG-EXP-020S2C-evidence.md) · [Decision](../../docs/research/record/COG-J-080.md)
