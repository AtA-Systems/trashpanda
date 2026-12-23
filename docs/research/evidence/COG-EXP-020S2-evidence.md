# S2 · Verify the T4 calibration without allocating compute

Owner: [COG-EXP-020S2](../record/COG-EXP-020S2.md)

[Report and reuse conditions](../../../reports/cognition/COG-EXP-020S2-report.md) · [Machine receipt](../../../reports/cognition/COG-EXP-020S2-t4.json) · [Protocol](../../experiments/COG-EXP-020S2-protocol.md) · [Decision](../record/COG-J-069.md)

The calibration used source revision `b2328d19be859e9c0c5e3851913e61d65b7b02eb`. With the corresponding runner and the published receipt in a checkout with PyTorch installed, use a CPU:

```sh
sha256sum reports/cognition/COG-EXP-020S2-t4.json
python scripts/bench_ms6_s2.py --verify reports/cognition/COG-EXP-020S2-t4.json
OMP_NUM_THREADS=1 python -m pytest -q tests/test_bench_ms6_s2.py
```

Expected receipt SHA-256: `d44cc8480a267e9051aba619cb057dc4f7377400e90238635c5b596559760b9c`. The receipt includes controller setup and execution durations; the report separately records teardown. The verifier matches the runner hash, model and batch configuration, both roles, recorded restart digests, FP16 loss tolerance, memory headroom, skip counts and throughput arithmetic. It does not execute a GPU kernel or prove a cross-session restore. The synthetic state itself was discarded.

For interpreting the receipt, `config` is effective batch, context, microbatch, warm-up count, measured updates and window updates, in order. `reference` and `replayed` cover model, optimizer, loss scaler, step, role and RNG state after update 131. The fixture and learning rate are derived from the step. The independent child loaded update 130 and reproduced the next update. Do not rerun the calibration simply to verify the stored numbers.
