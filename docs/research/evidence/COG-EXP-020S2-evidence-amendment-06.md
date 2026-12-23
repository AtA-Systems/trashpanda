# S2 · Constructed reader diagnostic

Owner: [COG-EXP-020S2](../record/COG-EXP-020S2.md)

Amends: [10M acquisition](COG-EXP-020S2-evidence-amendment-05.md) · [Panel lock](../record/COG-J-077.md) · [Decision](../record/COG-J-078.md)

Use revision `b5ef975` of `scripts/probe_ms6_s2.py` and the initialization and 610-step reader files pinned by `reports/cognition/COG-EXP-020S2-10m.json`. One controller read failed; the journal retained all 12 snapshots. After a successful noninteractive storage probe, resume retrieval of missing files only. All SHA-256 checks passed before scoring. The single CPU scoring pass took 304.925 seconds on two logical CPUs (Intel Core i9-10900KF), Python 3.12.3, Torch 2.15.0+cpu, NumPy 2.3.5, SciPy 1.16.3 and scikit-learn 1.7.2. No accelerator or training updates.

From the repository root with those packages installed, run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m scripts.probe_ms6_s2 CHECKPOINT_DIR NEW.json`. Files use `reader-LANG-SEED-fresh-STEP.pt`. Recovery of the private files is needed for model inference. Without them, run `python -m pytest -q tests/test_probe_ms6_s2.py` to reconstruct the panel, check split sizes, span indexing, variant balance and family accounting, and refit the surface controls.

The [report](../../../reports/cognition/COG-EXP-020S2-report.md#constructed-reader-diagnostic) uses `reports/cognition/COG-EXP-020S2-probe.json`. For each language/task/step, sum context counts over seeds 11, 23 and 47. Divide items by 324 and pairs or complete families by 108. Average the three task proportions for the language macro score. A pair requires both original and reversal; a complete family additionally requires the rewording. Repeated seeds are not independent examples. The shuffled control uses the same permutation (47) at both steps. The spelling control sees histograms of annotated spans only, not the entire utterance. No human labels, statistical significance claims or semantic pass thresholds.
