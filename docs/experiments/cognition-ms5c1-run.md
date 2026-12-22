# MS5C.1 · Execution lock

**21 December 2026 · COG-RQ-019.** The owner authorized the local diagnostic and one T4 run of the [reviewed design](cognition-ms5c1.md). No other training, additional runtime or reasoning fit. Keep all selection, control and gate rules in that document. The [practice and split inventory](../../reports/cognition/ms5c1-plan.json) is binding.

## Independent language diagnostic (locked before inference)

The [probe](../../scripts/ms5c1_probe.py) draws 64 repeat and 64 scope pairs with seed 19014 after excluding all practice groups, previous diagnostics, validation, confirmation and downstream swap reservations. Each assignment is used once per frozen encoder, no core calls. Check unordered facts with multiplicity, query, joint exact, record count and direct lookup, separately for conflict, supported and successful pairs. Split scope by three versus four records. Report against the 52/64 and 26/32 reference levels. This is a diagnostic, not another qualification or selection panel: neither a lookup success nor a duplicate loss substitutes for measuring the learned reader on both supplied and predicted fields. Stop on invalid data or failed integrity checks. Never change the fit, gate or selection rules based on probe outcomes. One local CPU pass, two threads, 120 seconds, no retries. Do not score any reserved material.

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m scripts.ms5c1_prepare "$INPUT" "$TRAIN"
timeout 120 uv run --no-sync python -B -m scripts.ms5c1_probe "$INPUT" "$ENCODERS" "$PROBE"
```
