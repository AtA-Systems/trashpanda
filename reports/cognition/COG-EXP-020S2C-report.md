# S2C · Continuation on the original 10M streams

Owner: [COG-EXP-020S2C](../../docs/research/record/COG-EXP-020S2C.md)

## First attempt · interrupted

23 December 2026, 23:16:40–23:36:25 UTC, 1,184.99 seconds including release. One Tesla T4 (15,637,086,208 bytes), PyTorch 2.14.1+cu130, CUDA 13.0. All twelve models started at step 610 on separate streams with three simultaneous GPU work slots. All retained scores improved; no learning rate had changed from 0.0003. **None converged.**

The controller stopped while publishing Spanish writer 23 at step 860 to Drive. The specific underlying API failure was not retained. The GPU was released. There were 17 successful Drive acknowledgements and 18 independently verified controller checkpoints across the run, counting intermediate generations. Six latest states were at 735 and six at 860. Retained progress totals 2,250 additional updates. Progress logs show at least 1,100 further updates not retained, including work awaiting transfer; these must be repeated and are not counted as distinct progress.

[Recovery evidence](../../docs/research/evidence/COG-EXP-020S2C-evidence.md) · [Decision](../../docs/research/record/COG-J-080.md)
