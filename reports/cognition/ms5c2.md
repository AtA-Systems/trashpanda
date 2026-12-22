# MS5C.2 · Learning-rate decay helped more than extra steps alone

**21 December 2026 · COG-RQ-019 · Optimization diagnostic.** On fresh supplied fields, a fourfold increase in updates at the same rate moved comparison success from 82.23% to 83.33%. Lowering the rate after 50k reached **88.43%** at 200k. Decay beat fixed at all three starts by 28, 47 and 13 pairs: 168 fixes against 80 breaks, a net **+5.09 percentage points**. At fixed rate, seed 18002 lost 29 pairs relative to its own 50k result. The duration effect was not consistent.

[Protocol](../../docs/experiments/cognition-ms5c2.md) · [Exact masks, trajectories and counts](ms5c2.json) · [Decision 049](../../docs/research/record/COG-J-049.md)

**What improved?** Of the 88 net gains, 70 came from edge, mixed and reconnect, where the reader should abstain because the requested fact is absent. Decay retained all 2,688 familiar answers at the final checkpoint. It helped even on previously unqueried name combinations (65 net gains), but those still scored 84.83% against 98.56% on seen combinations. Exposure was not randomized. Family, name and structure differences could contribute.

**What did not improve enough?** Decay reduced the late validation range in every start, yet none of the six fits met the stability rule. At 200k with decay, 18002 got 191/192 indirect pairs right; 18001 and 18003 got 139 and 146. The latter two still made substantial errors on missing evidence. The effect of schedule was smaller after validation selection: 1,532 versus 1,505 pairs (+1.56 points). Selection and fixed-duration performance answer different questions.

**Boundary.** These are three starts on the same 576 paired worlds, not 1,728 independent worlds. Each fit trained on the unchanged MS5C.1 stream for 40 passes, without any encoder or decoder calls. The 50k comparison here uses the identical matched prefix on the new panels, not the old MS5C.1 scores. Direct reversals all contain a distractor: there were too few untouched two-person groups to reproduce the single-fact half. No full bilingual qualification, convergence, capacity limit or interchange is established. The original gates remain unchanged. These panels are spent.

## Confirmation: same assignments, different schedules

Both members must be correct. Each seed sees the same 576 comparisons. Broken and fixed count changes going from the left policy to the right. The primary contrast is fixed to decay at 200k.

| Contrast | Seed | Before | After | Broken | Fixed | Net |
|---|---|---|---|---|---|---|
| fixed → decay | 18001 | 466 | 494 | 27 | 55 | 28 |
| fixed → decay | 18002 | 512 | 559 | 9 | 56 | 47 |
| fixed → decay | 18003 | 462 | 475 | 44 | 57 | 13 |
| fixed → decay | All | 1440 | 1528 | 80 | 168 | 88 |
| 50k → fixed | 18001 | 450 | 466 | 46 | 62 | 16 |
| 50k → fixed | 18002 | 541 | 512 | 52 | 23 | -29 |
| 50k → fixed | 18003 | 430 | 462 | 39 | 71 | 32 |
| 50k → fixed | All | 1421 | 1440 | 137 | 156 | 19 |
| 50k → decay | 18001 | 450 | 494 | 29 | 73 | 44 |
| 50k → decay | 18002 | 541 | 559 | 10 | 28 | 18 |
| 50k → decay | 18003 | 430 | 475 | 32 | 77 | 45 |
| 50k → decay | All | 1421 | 1528 | 71 | 178 | 107 |

### Exposure and retention

Seen means the two names occurred together as a comparison query during practice, ignoring order, predicate and answer. Partial means only one member’s query was seen. Familiar tasks count individual answers. The 50k prefix is counted once.

| Policy | Pairs / 1728 | Seen | Unseen | Partial | Familiar / 2688 |
|---|---|---|---|---|---|
| 50k | 1421 | 390/417 | 968/1239 | 63/72 | 2683 |
| fixed | 1440 | 388/417 | 986/1239 | 66/72 | 2687 |
| decay | 1528 | 411/417 | 1051/1239 | 66/72 | 2688 |
| fixed selected | 1505 | 397/417 | 1041/1239 | 67/72 | 2688 |
| decay selected | 1532 | 406/417 | 1060/1239 | 66/72 | 2685 |

### Comparison families (each out of 192)

| Family | 50k | fixed | decay | fixed selected | decay selected |
|---|---|---|---|---|---|
| conflict | 171 | 176 | 180 | 183 | 179 |
| dimension | 163 | 173 | 175 | 175 | 179 |
| direct | 170 | 173 | 182 | 181 | 186 |
| edge | 128 | 137 | 160 | 148 | 154 |
| independent | 186 | 184 | 184 | 180 | 187 |
| mixed | 139 | 133 | 159 | 145 | 154 |
| reconnect | 133 | 136 | 157 | 147 | 152 |
| repeat | 170 | 164 | 167 | 172 | 174 |
| scope | 161 | 164 | 164 | 174 | 167 |

### Direct reversal with distractor (out of 64)

| Seed | 50k | fixed | decay | fixed selected | decay selected |
|---|---|---|---|---|---|
| 18001 | 56 | 61 | 63 | 60 | 63 |
| 18002 | 58 | 56 | 63 | 61 | 63 |
| 18003 | 56 | 56 | 56 | 60 | 60 |

## Validation trajectories

Macro % weights all 16 families equally. Spread is the range in percentage points over 155–200k; late drop is the largest single-family adjacent decline in that window. Selection uses validation only. The last column is the selected checkpoint’s **confirmation** comparison count, not its validation score.

| Fit | 50k | 100k | 150k | 200k | Spread | Late drop | Stable | Selected | Pairs / 576 |
|---|---|---|---|---|---|---|---|---|---|
| decay-18001 | 88.28 | 84.47 | 91.02 | 92.87 | 2.64 | reconnect 21.88 | no | 200000 | 494 |
| decay-18002 | 95.41 | 96.39 | 98.14 | 98.63 | 1.37 | conflict 3.12 | no | 200000 | 559 |
| decay-18003 | 86.47 | 88.04 | 87.30 | 90.53 | 1.46 | mixed 6.25 | no | 65000 | 479 |
| fixed-18001 | 88.28 | 87.89 | 83.94 | 88.96 | 6.74 | dimension 31.25 | no | 80000 | 479 |
| fixed-18002 | 95.41 | 95.70 | 95.90 | 93.99 | 3.08 | mixed 15.62 | no | 115000 | 552 |
| fixed-18003 | 86.47 | 88.13 | 86.04 | 87.21 | 6.98 | reconnect 20.31 | no | 195000 | 474 |

## Execution and verification

One Tesla T4, 15,637,086,208 bytes VRAM; peak Torch allocation 542,776,320 bytes. Torch 2.14.1+cu130, CUDA 13.0. Six fits of 200,000 updates, batch 24. Both used 0.0006 through 50k; the decay schedule then reduced the rate to 0.00006 in 150 cosine steps. Matched core tensors were identical at every 5k check through 50k and differed at 55k. All 240 weight snapshots loaded strictly and matched their hashes. Selection was locked before the two bundles were published, restored and verified. No retries or recovery. Fitting with validation took 664.04 s of 2,400 s, allocation through release 843.91 s of 3,600 s. Account balance 794.30 → 794.05 units with a separate CPU session active. Confirmation after release took 3.57 s (4 s wall of 600 s), two Intel Core i9-10900KF threads, Torch 2.15.0+cpu, Python 3.12.3.

From the repository root in the research environment, replay selection, validation summaries, confirmation counts and contrasts without scoring models:

```sh
PYTHONPATH=.:src uv run --no-sync python -B -m scripts.ms5c2_tables reports/cognition/ms5c2.json
```

The [tables](../../scripts/ms5c2_tables.py) derive from the frozen [readout](../../scripts/ms5c2_report.py). Replaying masks cannot independently regenerate weights. Parent `872b0005076fdb42d17c6b259ef7564f6b11bd3d` plus the MS5C sources. SHA-256 pins at launch:

```text
1886e624693819ab024549ba5cbc6a0c9bed2b256ff291b939ed834040306feb  scripts/ms5c1_audit.py
c7d19978549197372d68f58192b784e25ce53b311916ee2eb2d26e1dd60f0c0a  scripts/ms5c1_eval.py
61d4b9d702b12df61e241e3d78f0650fe490e826c5bfb0e673ae2ab31195197e  scripts/ms5c1_monitor.py
62d781ad3c02fca23e7ea8c97cf734ff81b69193feb8c4f3e90d9f018e35028f  scripts/ms5c1_plan.py
d1bd1a923a8213d2e0794074e71df23829e972bc8a31badbee8f2884b7eb3b64  scripts/ms5c1_practice.py
c005c57a68bb2075181fcb37a7f87c6151ab5cfdc6b5fa72c13270b0b02b789c  scripts/ms5c1_prepare.py
2db9a011366c49df232248fdd262e44e911d41179a7d1bf307c0727abc33757d  scripts/ms5c1_probe.py
2e62da8ac2b4e5fd90261e7094b9a2c76c62a4f3f77592deeaed4e700bc66f48  scripts/ms5c1_reduce.py
2257519892eb44dc78f6d22b6f142824bb84dd52a5aae829ebb36cd332a5302f  scripts/ms5c1_report.py
0c2f9faeb64825ba097d0bd52a5ab595843f40bde7c1cb29c132d7915f844104  scripts/ms5c2_data.py
144990f2ed6b4ffccc8706ad3402c726e886555a9afd5b5fbc48ad7121f24d12  scripts/ms5c2_prepare.py
b673c2ccd151e239bbf5394158ef0d66a90370e0f24b807cc8ade401ab0a1581  scripts/ms5c2_report.py
a5e101b96bd125c486cd0173eef9d9035934042b21fe6b1afdf053c318ec495c  scripts/ms5c_preflight.py
2d737f941434475dfc63ad14c26f8fc55651b8d82075e6919cd82ed44bab6225  scripts/ms5c_worlds.py
d4a632dfc2856b8529447da0c3ddde60cd95768e420a814598099f903b2c76a2  scripts/train_ms5c1.py
5387be4576943dd7e9d347be575064ecca1946906539344009213c49d0c97e24  scripts/train_ms5c2.py
e33cc5c236100fcbf320e2f8cac1d3a2f2c6d0edbc26c8a3e064cd8c6ed8be45  docs/experiments/cognition-ms5c2.md
165610a040cdf0d07e63821470d6c1ad42dae207307d7ec0f2241366b28bdf01  reports/cognition/ms5c1-plan.json
22ef70596e7600470306aea404f9a7715ac33d9759e7b888798b116d90432cd7  runs/ms5c2/inventory.json
66ac77f96040af72628317ec76dab3a20556b08ff2a71f38a6d5d41256cde3ca  runs/ms5c2/confirmation.pt
ef76bd279ebbe8d119b49c964f41830fec855036883d5caaee89026abb84afac  runs/ms5c2/payload.zip
64c03a047c1889523dd9b0b1261ef26aafab76421e745dbe02f6036ec85311d8  runs/ms5c2/train/manifest.json
fb109ec6e3120a6266beb66bc0e6bf55a3a2bf9444e6b29b6d554e42f8b18455  runs/ms5c2/train/pack.pt
b1cb9461674e376651d1499bb992a21372ef0c46ba9d59d9a93a555d271a649b  runs/ms5c2/train/pins.json
```
