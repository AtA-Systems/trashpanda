# MS6 S2 · Preparation screen and T4 calibration

Owner: [COG-EXP-020S2](../../docs/research/record/COG-EXP-020S2.md)

## Preparation screen

**23 December 2026 · Stopped before training.** Neither language reached the required 190 usable documents out of 200. The genre minima were met but cannot compensate for that failure. No GPU allocation, model update, real checkpoint transfer or artifact publication occurred in this preparation run. There is no 10M or 100M acquisition result.

| Language | Usable | News | Explanation | Public information | Usable by WDS band (5–6 / 7–8 / 9–10) |
| --- | ---: | ---: | ---: | ---: | --- |
| English | 106 (53%) | 33 | 60 | 39 | 12/40 · 64/100 · 30/60 |
| Spanish | 99 (49.5%) | 76 | 23 | 53 | 21/40 · 59/100 · 19/60 |

Genre counts overlap, count only usable documents and use the full 200 as denominator, with 20 required per genre. Spanish contextual evidence suggested Latin America in 74, Spain in 42 and neither confidently in 84 (among usable: 59, 29 and 11 respectively). This is not verified authorship or origin.

**Method.** [Publisher reservations and scope](../../docs/research/record/COG-J-070.md) preceded reading HPLT rows. On CPU the selector processed 36,902 rows from 12 shard prefixes (150 MiB cached, 91,095,040 compressed bytes read in 64 KiB blocks). No random draw or training seed. Require the top language at ≥0.90, keep flag, no flagged personal data, provenance, 1,200–24,000 normalized UTF-8 bytes, prose-like register and structural checks. Within each band take the first eligible coverage rows in alternating 1,024-row score chunks, excluding already seen registrable domains and identical content across the sample. All 400 domains were distinct. This was a preparation panel only: no training manifest, story/alias clearance, near-duplicate certification or sealed evaluation set was built.

One automated reviewer per language inspected beginning, middle and end excerpts and revisited selected questionable cases. Reviewers screened for coherent native-looking prose, translation signals, mixed language, clutter, corruption and spam. They did not establish native authorship or provide independent human labels. Frequent English flags were awkward or inconsistent prose (28), spam or formulaic filler (17) and lists (11). Spanish flags included possible translations or calques (33), joined snippets or listings (25) and formulaic or spam-like copy (23). These are judgments on a filtered sample, not prevalence estimates for HPLT. Even reversing all English awkward-prose flags or all Spanish possible-translation flags would leave each language below threshold.

**Verification.** A second selection from the cached prefixes reproduced both panels and the source receipt byte-for-byte. Counts were cross-checked against the private decisions. [Replay and limits](../../docs/research/evidence/COG-EXP-020S2-evidence.md#preparation-screen). No replacement draw or training escalation.

## T4 calibration

**23 December 2026 · Synthetic diagnostic only.** Use these planning rates for matching workloads rather than booking another benchmark. No HPLT text, language experiment, evaluation labels or publishable weights were involved. [Protocol](../../docs/experiments/COG-EXP-020S2-protocol.md) · [Offline verification](../../docs/research/evidence/COG-EXP-020S2-evidence.md) · [Raw receipt](COG-EXP-020S2-t4.json)

## What was measured

One Colab Tesla T4 (15,637,086,208 device bytes), Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0. Run sequentially, seed 11. Each 10,720,896-parameter Transformer used six blocks, width 384, six heads, 1,536-wide MLP, 512 byte positions, deterministic math attention, FP16 autocast, FP32 AdamW and dynamic loss scaling. Each update accumulated four microbatches of eight windows, or 16,384 source bytes. Each window contained two synthetic 256-byte documents. The bidirectional reader predicted 77 masked bytes per window; the causal writer predicted all 512. Rates count **input bytes**, not targets or subword tokens.

| Component | Source bytes/s | Range over five windows | Peak allocated / reserved (MiB) | Skips | Fresh-process next update |
| --- | ---: | ---: | ---: | ---: | --- |
| Reader | 59,589 | 59,109–60,178 | 1,039.17 / 1,108 | 0 | Exact |
| Writer | 58,053 | 57,611–58,444 | 1,039.17 / 1,108 | 0 | Exact |

Five warm-ups per role followed by 125 timed updates in five 25-update windows. Divide 2,048,000 bytes by total timed seconds per role. Ranges are not confidence intervals. Timings include fixture construction, masking, transfers, forward/backward, clipping, optimizer and synchronization. Peak memory is the parent process’s PyTorch allocator, not total VM usage. Initial relative FP16 loss differences from FP32 were 0.0000595% and 0.0001103%, respectively; this is not a claim of long-run convergence parity.

The single request took 3.98 s to allocate, 104.58 s in remote execution and **110.73 s total through release** under a 900 s wall limit. Verified no active assignments after stopping. No replacement VM, retry or accelerator change. The controller verified both receipts before shutdown.

## Planning estimates, not measured full runs

| Cumulative S2 scope | Updates per trajectory including branches | Training estimate | Proposed all-in cap |
| --- | ---: | ---: | ---: |
| 10M per model | 610 | 34.0 min | 1.5 GPU-hours |
| 100M fresh and repeat | 11,590 | 10.76 h | 22 GPU-hours |
| Optional 1B fresh plus repeat control | 66,490 | 61.74 h | 123.5 GPU-hours |

For two languages × three starts, multiply the update count by `6 × 16384 × (1 / reader_rate + 1 / writer_rate)` to obtain seconds. Count the common 610-update prefix once. Double estimated hours and round up to a half hour for the proposed cap; each tier still needs approval. These estimates exclude real data input, validation, probe fitting, persistent checkpoint I/O and interruptions. They are not a guarantee that a tier fits one session.

## When to reuse it

Reuse for the same hardware, software family, body, attention backend, precision, optimizer, packing and batch dimensions. A new language, seed, data source or duration alone is not a reason to rerun. During already approved training compare the first 100 updates to these rates, separating I/O from compute. Revisit the schedule if drift exceeds 25%. For materially different shapes or kernels, profile just the changed path if authorized. Do not extrapolate directly to a new core or to [18Z’s FP32 graph workloads](18z-t4-benchmark.md).

## Recovery boundary

Each serialized state was 128,702,987 bytes (122.74 MiB). Serialization to memory took 0.160 s for the reader and 0.161 s for the writer. A fresh child process received each state via a pipe, reloaded it and independently took the next step in 7.98 s and 5.88 s including startup and verification. Both next losses and complete state digests matched the uninterrupted reference. There was **no durable checkpoint or VM-loss test**. Before real training, demonstrate persistent off-instance round-trip capacity for this state plus metadata and the previous good generation. Do not use the small-model checkpoint store or infer transfer time from RAM serialization.
