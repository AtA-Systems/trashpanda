# MS6 S2 · Independent language acquisition

Owner: [COG-EXP-020S2](../../docs/research/record/COG-EXP-020S2.md)

## Constructed reader diagnostic

**23 December 2026.** No consistent gain over initialization. The mean fraction of families with all three decisions correct fell from **29.0% to 7.4% in English** and **19.1% to 2.8% in Spanish**. Strong initial performance on one repeated negation pattern drives most of the difference. This does not show that learning to predict bytes impaired general comprehension.

Each cell below is a percentage across three starts. Item accuracy scores individual binary decisions (balanced; guessing baseline 50%). Family accuracy requires the original, reversal and rewording all correct. The shuffled column fits the trained features to permuted training labels and scores against intact assessment labels.

| Language | Task | Items initial → 10M | Families initial → 10M | Shuffled families 10M |
| --- | --- | ---: | ---: | ---: |
| English | Agent | 50.3 → 49.7 | 0.0 → 0.9 | 0.9 |
| English | Negation | 92.6 → 61.7 | 82.4 → 21.3 | 8.3 |
| English | Reference | 53.7 → 49.7 | 4.6 → 0.0 | 5.6 |
| Spanish | Agent | 47.5 → 50.6 | 0.0 → 1.9 | 0.9 |
| Spanish | Negation | 80.9 → 51.9 | 57.4 → 0.0 | 0.9 |
| Spanish | Reference | 48.8 → 50.3 | 0.0 → 6.5 | 12.0 |

The agent and reference decisions stayed near 50% at 10M. The small Spanish agent advantage amounts to two complete families across three starts versus one with shuffled labels. The shuffled probe exceeded the trained reference score in both languages. Position-only and span-spelling controls scored zero complete families throughout. These controls cannot exclude every shortcut: negation repeatedly contrasts “now” with “not” and “ya” with “no”. Even random initial features can make these tokens distinguishable to a fitted classifier.

This tests linear readout of annotated spans, not autonomous question answering. The fit uses 64 constructed families per task and language, with 36 different assessment families. The same few templates recur, and reference assumes specific gender associations for names. Results do not extend to writers, natural text, bilingual interchange or human-validated meaning. [Locked design](../../docs/research/record/COG-J-077.md) · [Verification](../../docs/research/evidence/COG-EXP-020S2-evidence-amendment-06.md) · [Decision](../../docs/research/record/COG-J-078.md)

## Exploratory acquisition

**23 December 2026.** All four groups improved on fixed validation at 610 updates. Each cell is a mean across seeds 11, 23 and 47. Readers predict 78,848 masked bytes; writers predict all 524,288 bytes. Compare losses within a row, not across tasks.

| Language | Component | Initial bits/byte | 10M bits/byte |
| --- | --- | ---: | ---: |
| English | Reader | 8.2183 | 4.5695 |
| English | Writer | 8.1816 | 2.4195 |
| Spanish | Reader | 8.1484 | 4.3404 |
| Spanish | Writer | 8.1077 | 2.1329 |

One Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0. Twelve serial trajectories took 3,258.41 seconds from request through release (5,400 allowed), including 2,221.82 seconds training and 732.74 seconds in checkpoint transfers. The remaining time includes setup, validation, serialization, recovery and teardown. Live step-250 recovery passed before the first reader continued. Estimated dense work including validation was 9.91 × 10¹⁵ FLOPs. [Receipt and replay](../../docs/research/evidence/COG-EXP-020S2-evidence-amendment-05.md) · [Decision](../../docs/research/record/COG-J-076.md).

Each language had 9,994,240 distinct training stream bytes, shared across six models (119,930,880 bytes processed overall). English: 9,921,080 characters and 1,666,344 word runs. Spanish: 9,781,292 and 1,595,818. Equal byte budgets do not imply equal linguistic exposure. Both earlier quality failures remain. This result establishes neither semantic transfer nor any benefit from fresh versus repeated text.

## Full-document curation screen

**23 December 2026 · Second preparation stop.** A separate model judged 166 of 200 English and 176 of 200 Spanish articles usable. Neither reached 190. All genre minima were met. No training stream was packed, no GPU was allocated and neither acquisition tier ran. The private audit articles are held out, not a training set.

| Language | Screened by Luna | Selected by band | Usable by band | Usable overall | News | Explanation | Public information |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| English | 803 | 40 / 100 / 60 | 31 / 84 / 51 | 166 (83%) | 113 | 108 | 104 |
| Spanish | 801 | 40 / 100 / 60 | 39 / 89 / 48 | 176 (88%) | 154 | 98 | 134 |

Bands are WDS 5–6, 7–8 and 9–10. Genre labels overlap and count only usable articles. The Spanish audit found textual context for Latin America in 111 cases, Spain in 78 and neither confidently in 11 (96, 75 and 5 among usable articles). These are context judgments, not verified origin.

**Selection.** Under the [prospective amendment](../../docs/research/evidence/COG-EXP-020S2-evidence-amendment-01.md), exclude prior panel sources, filter whole texts and present complete candidates without provenance to GPT-5.6 Luna. Of 211 English and 213 Spanish keep decisions, take only the first 40/100/60 per language in band order; extra decisions in closing batches do not replace audit failures. The resulting 400 domains were distinct. GPT-6.3 Astra independently reviewed each full text without access to Luna's labels or the thresholds. These are different automated reviewers, not independent human judgments. No random draw or training seed was involved.

**Disagreements.** The English audit rejected 11 cluttered pages, 7 fragments, 6 suspected translations, 4 poor-quality texts, 2 spam, 1 personal-data concern and 3 other cases. Spanish rejected 6 for clutter, 5 for suspected translation, 5 for personal-data concerns, 4 fragments, 2 poor-quality texts, 1 spam and 1 other case. A flag is not confirmation. Even accepting all clutter and translation flags would leave both languages below 190. The higher acceptance rates than the [first screen](#preparation-screen) do not isolate a curation effect: the samples, filters and review methods changed.

**Resources.** The controller used two logical CPUs on an Intel Core i9-10900KF host; no local accelerator. Cached compressed prefixes totaled 2,440 MiB; 1,870,004,224 compressed bytes were needed for replay. The first through last review calls spanned about 41 minutes including input processing and pauses. Codex CLI 0.177.4 reported 3,267,561 input tokens (925,696 cached) and 82,369 output tokens for 128 review calls, including three malformed-response retries and excluding two synthetic availability checks. Hosted hardware, billing and model sampling seeds were not observed. One intake restart reused recorded decisions. A speculative range fetch timed out; only complete ranges were appended, and normal consumption used verified prefixes. [Offline replay](../../docs/research/evidence/COG-EXP-020S2-evidence-amendment-02.md) reproduced both selections and the gate. [Stop decision](../../docs/research/record/COG-J-072.md).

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
