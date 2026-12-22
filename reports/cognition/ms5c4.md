# MS5C.4 · All three equality readers qualified under Option A

**22 December 2026 · COG-RQ-019.** All three locked readers passed the [amended qualification protocol](../../docs/experiments/cognition-ms5c4.md) behind the frozen English and Spanish language partners. Every start achieved 22/22 on single-assertion reversals and 64/64 on reversals with a distractor. Each of the four routes produced all 2,688 familiar answers correctly. No training, reselection or partner changes. [Decision 052](../../docs/research/record/COG-J-052.md) · [Masks, diagnostics and gates](ms5c4.json).

**Five comparison pairs failed on at least one route.** Out of 1,794 paired readings (598 shared assignments × three starts), 1,789 succeeded on all four routes. English input produced both correct outputs on 1,793; Spanish input on 1,789. This is a descriptive total, not 1,794 independent worlds. The decision requires every per-start gate below.

- **18001:** Spanish input missed four equal-frequency scope pairs. All four failures coincided with incorrect fact extraction; supplied fields passed. Two individual conflicts drew unsupported assertions and two supported queries drew refusals. Five Spanish scope pairs had imperfect fields, but only two failed deterministic lookup. Extraction errors alone do not explain every downstream failure.
- **18002:** one dimension pair failed on supplied fields and both input languages. The reader made an unsupported assertion instead of abstaining. All comparison fields were exact.
- **18003:** no comparison failures. Across all starts the decoders made zero errors on supplied target meanings. This diagnostic does not replace the generated-output gates.

**Controls.** Query-only scored zero complete supplied direct reversals on both sets. Blank answers were rejected everywhere. Neither control passed comparisons. Original reinstall reproduced the initial codes, grids, tokens and text exactly, with identical weight fingerprints. The original reader failed the comparison and singles requirements on every start.

**Limits.** These are closed, controlled templates with 34 known identities. The 22 singles were fresh standalone inputs, not novel pairings: every pair had appeared in the 18A bank and in larger MS5C queries. The descriptive two-sided Wilson 95% interval for 22/22 is 85.13–100%, not equivalent to a larger sample. The [inventory](ms5c4-inventory.md) describes availability **before** this run. All 22 groups and this entire panel are now spent. The 640 downstream groups remain reserved. C was chosen after the C.3 comparison; this is a fresh composition check of a selected candidate, not a blind refit. It establishes a reading reference, not learned reasoning or completed interchange.

## Decision by start

Direct and singles show the lowest success count across the five gated metrics. Scope shows the lowest count within each stratum. Worst loss is the largest original-minus-selected retention difference, with gains counted as zero.

| Seed | Singles / 22 | Direct / 64 | Other minimum / 64 | Equal / 32 | Unequal / 32 | Worst loss / 128 | Controls | Pass |
|---|---|---|---|---|---|---|---|---|
| 18001 | 22 | 64 | 60 | 28 | 32 | 0 | True | True |
| 18002 | 22 | 64 | 63 | 32 | 32 | 0 | True | True |
| 18003 | 22 | 64 | 64 | 32 | 32 | 0 | True | True |

## Selected reader by family

Totals pool the same assignments across starts for description only. Supplied = answer codes on correct fields. EN and ES codes use predicted fields. Language arrows report exact generated answers. Both requires both output languages for the indicated input. A comparison success requires both members. Familiar tasks count items.

| Family | N | Supplied | EN codes | ES codes | EN→EN | EN→ES | ES→EN | ES→ES | EN both | ES both |
|---|---|---|---|---|---|---|---|---|---|---|
| direct | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 |
| independent | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 |
| edge | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 |
| reconnect | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 |
| mixed | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 |
| conflict | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 |
| repeat | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 | 192 |
| scope | 192 | 192 | 192 | 188 | 192 | 192 | 188 | 188 | 192 | 188 |
| dimension | 192 | 191 | 191 | 191 | 191 | 191 | 191 | 191 | 191 | 191 |
| singles | 66 | 66 | 66 | 66 | 66 | 66 | 66 | 66 | 66 | 66 |
| polarity | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 |
| roles | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 |
| combined | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 |
| sense | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 |
| note | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 |
| day | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 |
| action | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 | 384 |

## Language diagnostics on comparison pairs

| Seed | Input | Facts | Query | Both fields | Lookup | Codes | Both outputs |
|---|---|---|---|---|---|---|---|
| 18001 | en | 598 | 598 | 598 | 598 | 598 | 598 |
| 18001 | es | 593 | 598 | 593 | 596 | 594 | 594 |
| 18002 | en | 598 | 598 | 598 | 598 | 597 | 597 |
| 18002 | es | 598 | 598 | 598 | 598 | 597 | 597 |
| 18003 | en | 598 | 598 | 598 | 598 | 598 | 598 |
| 18003 | es | 598 | 598 | 598 | 598 | 598 | 598 |

## Reproduction and custody

CPU only, Intel Core i9-10900KF, two Torch threads, Python 3.12.3, Torch 2.15.0+cpu, tokenizers 0.23.3. Seed 19020. Frozen equality steps 125k/175k/115k for 18001/18002/18003 respectively. The [generator](../../scripts/ms5c4_data.py) produced 2,092 rows, including 44 single-assertion rows. Before scoring, an interrupted dummy test and a fixture return-type error were corrected without real inference. Synthetic, balance and exclusion checks passed. One real CPU readout, 74.55 seconds of 600 seconds; no recovery or repeat. Offline reduction from retained raw records was byte-identical. Public verification rederives counts, controls, decisions and descriptive Wilson intervals from masks, not predictions from weights. See the protocol for the independent replication boundary.

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m scripts.ms5c4_report verify reports/cognition/ms5c4.json
uv run --no-sync python -B -m scripts.ms5c4_summary reports/cognition/ms5c4.json
```

Frozen SHA-256 pins (source baseline `872b0005076fdb42d17c6b259ef7564f6b11bd3d` plus research changes):

```text
1eba4b9a51cef09f0dac282771a2df80dd09a942b8f53edc8de3dce950f90af3  scripts/ms5c4_data.py
786c5a4a4716f75c7b9fe697690f66eb106d2481c84dcc0f309da2b6b35d8e72  scripts/ms5c4_eval.py
2d4b1b1ba19f4c2063976e52f388d119e930559c23191f4401f65c09f9722c1d  scripts/ms5c4_inventory.py
9119bb66899c37fd3b898b81e26c601bfbcb15b4de65f2a1d7df94262a383b0c  scripts/ms5c4_report.py
1fc56555d7b42a0214c019890d1a34e18f03562cb370e14bd1fe2bbcd08b88d0  scripts/ms5c4_summary.py
c7d19978549197372d68f58192b784e25ce53b311916ee2eb2d26e1dd60f0c0a  scripts/ms5c1_eval.py
2e62da8ac2b4e5fd90261e7094b9a2c76c62a4f3f77592deeaed4e700bc66f48  scripts/ms5c1_reduce.py
40a57aa23998656ce2de9eddbb91fb6a03117c31aabe74f61e17b4beb8a32e06  scripts/s18b_system.py
73f52cf74fb4f8874506464e87de82fc0b1c0b7336c9d7c21d427035bb7e3a3b  scripts/s18b_model.py
1fc19410783692900d7f9e5b21e29ff346143e9af2c304fa2c7a3eff24c3aa27  scripts/s18b_schema.py
a5e101b96bd125c486cd0173eef9d9035934042b21fe6b1afdf053c318ec495c  scripts/ms5c_preflight.py
bcff6d70311f49413bcd1b2a1707e3fe5f9d501ad62c362e0a34b9e00463a861  tests/test_ms5c4.py
a370a148ef8f18feffcc0ebb75465e4fc363c1433af31a2ca68cd7174522003f  tests/test_ms5c4_data.py
8519a87b56b291e45fd514f9210f486a957750af29936ddcd24e058a1d00cd3c  tests/test_ms5c4_inventory.py
f5180a2105118435b5d0909b572e01d0fdc5f85e8bfbf64e276cbf3cb3767e73  docs/experiments/cognition-ms5c4.md
332603d406b423cffd735934b16c831f153e047ee85e5171d2f7f449eef02654  reports/cognition/ms5c3.json
20770d5a9c239cb9f0dd31826f4947814039dee48a1de7a622b6551df43d83ac  reports/cognition/ms5c3-probe.json
539b59f41d932d68d79299f225d724cf9e1bdfaf036a93385934d0c654a943eb  reports/cognition/ms5c4-inventory.json
2eae7c80ade9135768ba9c5a7ff7c955a77a86532c95c21e6bc76b4336b19a1c  reports/cognition/ms5b2b.json
879895b960656469a84c3cfa28265122861719da7791291a60f2285e7fca488b  runs/ms5c4/panel.json
b7ef389a1f62e75b198f8728c0a7210297214a3db25690f18ea4c537323d1a09  runs/ms5a/input/g22-18001-categorical.pt
0d6b46161366a93d9250891c7064fcc3042a408715d73ce56c46f72bfd3db19a  runs/ms5a/input/g22-18002-categorical.pt
1de784f7bec2cba0adaa4dcbd852f16bd070e6f28bf745ffe496c031cc788dfa  runs/ms5a/input/g22-18003-categorical.pt
64c03a047c1889523dd9b0b1261ef26aafab76421e745dbe02f6036ec85311d8  runs/ms5a/input/manifest.json
ced25144705d3b1c3734936c2861cb5d662f664c9b57a7bbd942a2c97c897cbc  runs/ms5a/input/tokenizer.json
b640820ba95d7e6736fce494b9745b551f6275f8acfb5f3384b94d9931b12ae6  runs/ms5b2b/weights/selected-18001-en.pt
a6138154d0520b7c5f15ecc850dcc51a4f1db85f301d690d0fb0d72296628e1f  runs/ms5b2b/weights/selected-18001-es.pt
cc2cf74ec5ee8e45bf3ff3bd7d143ad6fee514a97f669a9e2fdf6c583307193f  runs/ms5b2b/weights/selected-18002-en.pt
e335cd3cbb853af1cdee12ce199cf9bf3212c81619fe8f9aec1a407163b3c756  runs/ms5b2b/weights/selected-18002-es.pt
81a74e8a42392f03a4e86e33cf9df30f115c2f15e58c00f0d01b926b51cad2f8  runs/ms5b2b/weights/selected-18003-en.pt
72117d7827edccbce30663cbab532ff6a0810bd843182cd150190e18faf10759  runs/ms5b2b/weights/selected-18003-es.pt
a096a35d50e516f7bb14f233b85241bcdcd21cce194b49a2b4bd1d701d5c404c  runs/ms5c3/raw/equality-18001-125000.pt
15e0c381e6cad18b7bea5853da44e1b49ded191745f7313db2eea32457899e44  runs/ms5c3/raw/equality-18002-175000.pt
9f90df472dc7e694891be11adeb116603e0f2d5e390ff2d62bdbb7bfe4f49ff0  runs/ms5c3/raw/equality-18003-115000.pt
```
