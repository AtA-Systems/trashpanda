# S2C · Intermediate reader diagnostic

Owner: [COG-EXP-020S2C](../record/COG-EXP-020S2C.md)

Amends: [Original evidence](COG-EXP-020S2C-evidence.md) · [Decision](../record/COG-J-083.md)

At 10:37 UTC on 24 December 2026, best committed English reader validation losses for seeds 11/23/47 were 3.8566/3.8381/3.8760 bits per byte. Pin seed 23 at update 8485 before scoring. The off-VM snapshot matched its receipt. Continuation was still running; this is not a terminal selection. No new GPU allocation, restart or training change.

From the repository root, with the versions and private checkpoint digest in `reports/cognition/COG-EXP-020S2C-probe.json`, run:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m scripts.probe_ms6_s2c "$CHECKPOINT" new.json
```

One two-thread x86_64 CPU evaluation took 29.97 seconds. Restore the original trajectory and verify its best step, then reuse the [locked panel and readouts](../record/COG-J-077.md). Compare English seed 23 only from `reports/cognition/COG-EXP-020S2-probe.json`, including its unchanged position and spelling controls. Shuffled-label item hits for the new snapshot were 51/51/56 in agent/negation/reference order, with zero complete families. The [report](../../../reports/cognition/COG-EXP-020S2C-report.md#intermediate-english-reader) gives the matched results. Repeated constructed items are not a fresh qualification test.
