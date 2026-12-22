# MS5E.W2 · Twelve concurrent tool-core workloads on one T4

[Protocol](../../docs/experiments/cognition-ms5ew2.md) · [CPU baseline](ms5ew1.md) · [Preparation](../../scripts/ms5ew2_prepare.py) · [GPU runner](../../scripts/ms5ew2_gpu.py) · [Verifier](../../scripts/ms5ew2_verify.py)

**The concurrent screen passed for discrete behavior and projected cost.** All twelve stream windows overlapped for **42.087 of 42.665 seconds**. The T4 processed **55,387 requests/s** across the mixed workload. Every recorded decision matched W1. Raw logits differed across widths and devices, so these configurations are not interchangeable for bit-exact scoring.

[Reduced results](ms5ew2.json) · [Sealed observations](ms5ew2.json.gz) · [Local tests](../../tests/test_ms5ew2_gpu.py) · [Replay tests](../../tests/test_replay_ms5ew2.py)

## What ran in parallel

One GPU, one process, twelve non-default CUDA streams. Each of the three W1 initializations (18001–18003) had its own model copy and buffers at each physical width (64, 256, 512, 1,024). No optimizer, fitting, language forward or split assignment. This is a test of **co-scheduled inference**, not of parallel gradient updates. No serial benchmark was run.

Every stream ran 425 waves. Each wave combined original untrained actions and a separate scripted workload control, each half processing the same 32 successive W1 requests. Larger widths repeated that block to keep all configurations active. Width 1,024 means 512 lanes per driver, **not** 1,024 distinct worlds. The last wave includes padding. Commands were captured before timing, submitted round-robin with pinned asynchronous transfers and synchronized at the end, not after each configuration. Device event windows measure overlapping work in flight; they do not prove every kernel ran simultaneously.

The device code packs validated anonymous categorical fields and isolated two-record maps rather than sending Python source callbacks through the model. The model sees only event fields and explicit state. Literal requests consult the local sandbox table or its exact-key fault. An invalid lookup does not receive a second logical turn. The static graph still computes blank second lanes for terminal requests. The scripted path is an independent load driver, not evidence of learned success. Its outputs never replace a network decision in the actual stream.

## Throughput and interpretation

| Measurement | Result |
|---|---:|
| Mixed timed requests, all streams | 2,363,094 |
| Requests per driver, including workload repeats | 1,181,547 |
| Logical specialist calls / physical forward lanes | 3,455,553 / 4,732,800 |
| Submission / overall timed wall | 41.952 / 42.665 s |
| GPU busy, 170 samples at 250 ms intervals | mean 99.62%, median 100% |
| Peak process tensor allocation / peak sampled device memory used | 464.1 / 2,321 MiB |
| Projected aggregate time for 1,737,120 requests | 31.36 s versus 300 s screen |
| Projected aggregate time for 120 such workloads | 62.73 minutes |

The last two numbers divide workload size by *shared* throughput. They are not a measurement of one validation run or an estimate for a particular isolated width. All seeds are competing for one device. A large fraction of GPU busy samples means the device was executing work, not that it attained peak arithmetic efficiency. Padding and scripted work cost real time. With no serial measurement we cannot infer the utilization or speedup of a serial alternative.

| Physical width | Requests per stream | Three stream windows (range, s) | H2D / graph / D2H (ms) |
|---|---:|---:|---:|
| 64 | 27,162 | 42.15–42.58 | 0.022 / 45.585 / 0.015 |
| 256 | 108,648 | 42.16–42.64 | 0.029 / 53.510 / 0.018 |
| 512 | 217,296 | 42.43–42.64 | 0.041 / 57.976 / 0.015 |
| 1,024 | 434,592 | 42.22–42.60 | 0.059 / 65.210 / 0.019 |

Transfers and graph times are medians across the three per-stream medians (14 sampled waves per stream). The event intervals include contention. They cannot be added across streams or used to identify an optimal batch size. Timings include transfers and graph replay but not provisioning, host fixture construction, graph capture, probes or result archival. The device path differs from W1 in scheduling, transport implementation and representation of validated input; do not attribute the difference to hardware alone.

## Correctness and next decision

All 12 configurations matched the complete [W1](ms5ew1.md) discrete record for both streams. No nonfinite flags, weight drift or inconsistent repeats. The verifier checks the complete output hash after reconstructing repeats and padding. Untrained actual actions still produced **zero valid calls**. The scripted stream exercised all 12,557 intended lookups per crossing. Neither the high throughput nor script success says the core has learned to use the tool.

Within each configuration, the 52 probe inputs matched under reversal and object renaming; the first probe also matched in isolation. Every GPU configuration had some logit differences from CPU; maximum absolute difference across the probe bank was 1.073 × 10⁻⁶. All nine larger-width probe hashes differed from the corresponding GPU width-64 hashes. Lock a single numeric configuration before any scoring. No tolerance was substituted for the discrete or within-configuration tests.

**Decision:** a concurrent T4 approach merits a full-workload preflight. That separate decision must address exact configuration, grouping, isolation, cost and exposure before any fit. The present timing block reuses the public W1 fixtures and does not measure a full schedule of distinct combinations, training, gradients or checkpoint selection. The [E.2 language gate](ms5e2-language.md) remains failed.

## Custody and reproduction

22 December 2026, one Google Colab Tesla T4 (15,637,086,208 bytes), Python 3.13.18, Torch 2.14.1+cu130, CUDA 13.0. Original CPU starts regenerated and checked with deterministic FP32 on the controller before allocation. One allocation, **77.043 s of 600 s**, including provisioning, upload, calculation, verified download and stop. No retries or upgrade. Storage probe passed before allocation. No sessions before or after. Balance displayed 792.54 compute units before and immediately after; this is not a billing measurement. No checkpoints or credentials were transferred to Drive.

Base checkout `b2f22bd2e64238aff7ea9a438872d8a8659a269e` plus uncommitted research files; exact source hashes are recorded in the archive plan. Controller payload SHA-256 `9a830e243daf860235a1f7f220de60f8889eac5f2b81d5702d7e20cd01e01d4e`. Plan `5f98b2cd63255dfbd2b79db2bb3f05d9fb0b9b80677c5e060bc09668d6eb5c91`. Download SHA-256 `d32ff780174c7b4c4e3dd2c96aaf61924a6dd78c0dd04c96585796431872ab28`. Portable raw SHA-256 `c36f24776c4e6d544d64183202dd79a42279738e0906bf2e4eb0c51057b5b8e4`.

Offline, without a GPU, local controller, credentials or neural inference:

```sh
PYTHONPATH=.:src OMP_NUM_THREADS=1 python -B -m scripts.ms5ew2_verify reports/cognition/ms5ew2.json.gz reports/cognition/ms5ew2.json
```

This reproduces the reduction, not the measured runtime. The archive contains transfer/graph samples, telemetry, probe checks and full output hashes; `outputs` stores one hex-encoded byte tensor of shape 2 × 13,581 × 39 per stream (actual then control), before workload replication. The 39 bytes encode the initial proposal, executed action, status, four return-state fields, second proposal, executed second action, final status and finite flag.
