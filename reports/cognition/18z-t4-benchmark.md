# 18Z disposable T4 throughput benchmark

**Decision:** Test 18 independent model graphs on 18 CUDA streams in the next
trainer integration. This cleared the prespecified ≥10% throughput gate against
the faster serial trio. It does not authorize a training campaign or establish
learning quality. No study training data, learned weights or validation scores
were used. The timing test ended early because all planned modes finished.

## Results

Updates are single-model forward + backward + independently clipped AdamW step,
16 examples each. Median and min–max across five synchronized windows of 216
updates (72 per architecture) after six warm-up updates per resident fit.
GPU busy is the median sampled NVIDIA kernel activity, **not** arithmetic
occupancy. Memory is PyTorch peak allocated / reserved during measurement in
GiB, not total device usage. Rows in execution order.

| Execution | Fits | Updates/s | Range | GPU busy | GiB alloc / reserve |
|---|---:|---:|---:|---:|---:|
| Serial eager trio | 3 | 21.18 | 20.90–23.03 | 37% | 0.48 / 0.96 |
| Serial eager, all resident | 18 | 21.09 | 20.87–21.39 | 37% | 1.74 / 4.47 |
| Eager, independent streams | 18 | 21.23 | 21.09–22.67 | 37% | 1.68 / 4.10 |
| Six-lane vectorization by shape | 18 | 39.61 | 39.11–40.30 | 100% | 3.54 / 12.80 |
| Serial trio with graph replay | 3 | 52.28 | 51.94–52.59 | 100% | 0.26 / 0.73 |
| Three concurrent six-lane graphs | 18 | 38.98 | 38.47–39.65 | 100% | 0.60 / 8.83 |
| **18 independent graph streams** | **18** | **72.55** | **71.78–73.56** | **100%** | **1.53 / 4.28** |
| Serial eager trio repeat | 3 | 21.58 | 21.40–22.52 | 38% | 0.48 / 0.96 |

The winner processed ~1,161 examples/s, **3.43×** the initial serial baseline
and **1.39×** the serial graph trio. Residency or streams alone were not enough.
Replay avoids repeatedly issuing each individual operation from Python, though
we did not independently profile host stalls. All graph modes also use
capturable AdamW. Multiple modes reached 100% activity at different throughputs.
The winning run's median reported device memory usage was 5,001 MiB.

## Scope and reproducibility

- Source `abca2be`, [protocol](../../docs/experiments/cognition-18z-benchmark.md),
  `scripts/bench_s18z.py`. One Tesla T4, Torch 2.14.1+cu130, CUDA 13.0,
  deterministic FP32 math attention. Width/depth: 96/2, 224/2, 184/4.
  Starts 18001–18003 and 18101–18103. Serial trio uses first start. Inputs:
  synthetic token/label ring from seeds 7300–7307; parity seeds 4800–4805.
- Reproduce on an authorized T4 with `PYTHONPATH=.:src:scripts python scripts/bench_s18z.py MODE`.
  Modes: `parity`, `trio`, `resident`, `streams`, `batched`, `graph_trio`,
  `graph_batched`, `graph_streams`, `trio_repeat`. Run in fresh processes.
- First-update six-lane checks passed on all shapes. Every timed mode verified
  finite final states and optimizer cursors. Maximum absolute difference in
  sampled lane-zero warm loss or gradient norm versus serial: 0.00000573 or
  less. These checks are not guarantees of long-run numerical equivalence.
- Confirmed release at 396.42 seconds of 1,800 allowed; zero active assignments.
  One allocation, no restart or recovery. Raw report SHA-256:
  `7dd2ab89adc9e8d1b216379a8b512e0d6a2c3633150bd7ee1a0e8aaadaf49994`.
  Report, source archive, plan, timing medians and release receipt verified.

## Before training

This is a short fixed-order comparison on one GPU with GPU-resident inputs.
At 72.55 updates/s, 630k–1.17M updates would be 2.41–4.48 hours **only if**
that steady-state rate held. Do not use that extrapolation as a budget. Test
real batch staging, learning-rate changes (device-side scalars or recapture),
validation, independent stopping at different active counts, checkpoint transfers,
restore/recapture and sustained clocks. Check an extended eager-vs-replay
trajectory with non-identical inputs across all lanes. Benchmark fallback to
fewer streams as fits finish. Revisit the [proposed trio schedule](../../docs/experiments/cognition-18z.md)
before spending any training budget.
