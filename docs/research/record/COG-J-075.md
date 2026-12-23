# Journal 075 · Authorize exploratory 10M acquisition

[COG-J-075 · Journal](../journal.md) · 2026-12-23 · COG-RQ-025

**Decision:** Proceed with the [S2](COG-EXP-020S2.md) 10M feasibility tier only. For this exploratory run the 95% prose screen is descriptive, not a launch criterion. Both prior failures stand. No new panel, semantic qualification, corpus endorsement or public release. Use the matched [automatic streams](../evidence/COG-EXP-020S2-evidence-amendment-03.md), not the model-selected variant. No change to the frozen protocol or previous observations.

Replace a separate pre-training recovery demonstration with the first live full checkpoint. After verifying off-instance capacity and a noninteractive small-file probe, require verified durable writes before advancing. After the first 250 updates, remove the worker file, exit, retrieve the verified remote generation and compare reconstructed model, optimizer, scheduler, scaler and RNG state in a fresh process before update 251. Stop on mismatch. This is a restart on the same accelerator, not a VM-loss test.

Use one T4 for English and Spanish readers and writers, starts 11, 23 and 47. One nonrenewable 90-minute clock from request through release, including transfer, validation, failed work and restart. Reserve teardown time. Retain the 1.5 × 10¹⁶ FLOP ceiling. Run `PYTHONPATH=src python -m scripts.train_ms6_s2` with `--arm fresh --target 610`, a controller-provided remaining allowance and the automatic 10M directory. Use fixed validation at zero and 610; intermediate durable generations are recovery points only. Require lower mean primary loss across starts for each language and role. Keep conditional extensions separate; no 100M or 1B launch under this decision.
