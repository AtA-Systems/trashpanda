# S2 · Exploratory 10M acquisition

Owner: [COG-EXP-020S2](../record/COG-EXP-020S2.md)

Amends: [S2 evidence](COG-EXP-020S2-evidence.md) · [Scope](../record/COG-J-075.md) · [Decision](../record/COG-J-076.md)

Run `python scripts/verify_ms6_s2.py reports/cognition/COG-EXP-020S2-10m.json` to recompute the [reported means](../../../reports/cognition/COG-EXP-020S2-report.md#exploratory-acquisition), denominator, update coverage, recovery digest agreement, wall and dense work checks. This verifies receipt consistency, not independent inference. The controller matched all 48 acknowledgements against private storage receipts and worker events. Intermediate generations are rolling recovery points, not permanent artifacts. No training text or model state is published.

Worker revision `a469a425d04b785211df287eea81cb9b4790db13`, [automatic 10M files](COG-EXP-020S2-evidence-amendment-03.md). Run the [launch recipe](../record/COG-J-075.md) once per language, role and seed. The worker CLI documents the binary checkpoint channel. For the first English reader (11), use `--restart-at-250`, wait for exit 75 after local deletion, then restore the verified file and pass `--resume FILE 250 SHA256 --expected-state DIGEST` with the remaining time. The original and reconstructed states matched. No step was repeated. No independent VM-loss or next-update equivalence claim.

Estimate validation at one third of training FLOPs per byte: 24 primary and 12 whole-word forward passes over 524,288 bytes each. The accounting excludes optimizer and host operations. Source counts sum Unicode code points and Python Unicode word runs (regular expression `\w+`) per packed fragment, ignoring incomplete UTF-8 only for those counts. Actual training consumes every byte.
