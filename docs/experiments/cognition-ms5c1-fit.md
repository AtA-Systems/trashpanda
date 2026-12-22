# MS5C.1 · Training and confirmation execution lock

**21 December 2026 · COG-RQ-019 · Single authorized run.** [Reviewed protocol](cognition-ms5c1.md) · [Independent probe lock](cognition-ms5c1-run.md) · [Probe output](../../reports/cognition/ms5c1-probe.json) · [Practice and reservation hashes](../../reports/cognition/ms5c1-plan.json). No changes to the reviewed intervention, budgets, gates or selection. Probe groups were drawn after excluding all practice and reserved groups. Do not reuse them.

## Fixed boundaries

- Source baseline `872b0005076fdb42d17c6b259ef7564f6b11bd3d` plus the hashed MS5C sources in the report. Use the original `manifest.json`, `tokenizer.json` and three generation-22 categorical systems pinned by [MS5A](../../scripts/run_ms5a.py). Install the six selected MS5B.2B encoders verified by [MS5C.0](../../scripts/ms5c_preflight.py). Synthetic data only. No transitive targets.
- Training input is only the manifest, hashes, and tensors of clean training and validation fields and direct codes. No confirmation tensors, tokenizer or partner weights on worker. All 120,000 targets and split pins must match the audit. Train three independently initialized 260,182-parameter cores with the [trainer](../../scripts/train_ms5c1.py), no partner updates. Reuse deterministic math attention and CUDA graph warmup/reset from MS5B.2. Fixed 50k updates per fit, ten passes, batch 24. Check cursors, optimizer moments and parameters every 250 updates. Store all 150 inference snapshots, cumulative mean losses/pre-clip norms, all validation counts and mean of the 16 family losses. Ties include the winner in both counts. Do not use plateau timing to choose checkpoints.
- One T4, 60 minutes from request including transfer and release, fit capped at 2,400 seconds. Single complete trajectory is the publication boundary. No resumable optimizer checkpoints. Verify the downloaded shards, rederive initial hashes, reload every state strictly and lock selection before confirmation. Publish the trajectory after controller verification; restore and compare every shard before release. No credentials on worker. Retain incomplete attempts, fail closed on integrity/transfer/budget failure, no automatic retries. Release on exit.
- After release, one local CPU confirmation, two Torch threads, ten-minute cap on inference. Observe original, 5k, terminal, selected, query-only and blank controls, and reinstall the original core for exact replay. Collect code and both text outputs on a single core call per input. Scores and ablations use the original design thresholds. Decoding supplied answers, lookup and exact input fields are diagnostics, not substitutes for those gates. Verify aggregate counts and gate decisions from retained observations offline. Use the original Wilson convention; intervals condition on fit and family, not a population of training seeds. No selection or retraining from confirmation.

## Portable sequence

Use new destinations for a separately authorized reproduction. `INPUT` and `ENCODERS` are the original MS5A and selected MS5B.2B directories, not shipped in Git. First run the [audit](cognition-ms5c1.md) and [preparation](cognition-ms5c1-run.md), with `TRAIN=$STUDY/train`. Only the training command requires a GPU. The study directory on the controller contains `train`, `raw`, `cores`, `out` at completion.

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
uv run --no-sync python -B -m pytest -q tests/*ms5c*.py
uv run --no-sync python -B -m scripts.train_ms5c1 run "$TRAIN" "$STUDY/raw"
uv run --no-sync python -B -m scripts.ms5c1_report lock "$TRAIN" "$STUDY/raw" "$STUDY/cores"
# Verify publication and release before local readout.
timeout 600 uv run --no-sync python -B -m scripts.ms5c1_eval "$INPUT" "$ENCODERS" "$STUDY/cores" "$STUDY/out"
uv run --no-sync python -B -m scripts.ms5c1_report build "$INPUT" "$STUDY" "$REPORT"
uv run --no-sync python -B -m scripts.ms5c1_report verify "$REPORT"
```
