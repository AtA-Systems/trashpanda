# MS5C.3 · Explicit equality improved all three readers

**22 December 2026 · COG-RQ-019 · Supplied-field diagnostic.** At 200k updates, explicit equality answered **1,726/1,728** comparison pairs correctly (99.88%), versus 1,539 (89.06%) for the original and 1,544 (89.35%) for rebalanced practice. All three equality fits met the late validation stability rule; none of the other six did. All arms answered 2,688/2,688 familiar items correctly at 200k.

[Protocol](../../docs/experiments/cognition-ms5c3.md) · [All masks and trajectories](ms5c3.json) · [A protocol](../../docs/experiments/cognition-ms5c3-probe.md) · [A observations](ms5c3-probe.json) · [Decision record](../../docs/research/record/COG-J-050.md)

## What changed

**A · Rename the people.** We tested 27 frozen C.2 snapshots on matched groups with the same predicates, roles, order and answers up to renaming. Seed 18002 already led at the earliest sampled checkpoint, 5k. At 200k, switching to previously unqueried pairs cost 31, 6 and 51 net pairs respectively out of 256. On 384 individual indirect prompts with unseen queries the three readers gave 58, 1 and 52 unsupported names and 35, 1 and 53 false conflict responses. For example, of 26 unseen indirect prompts asking about Belén, 18001 missed 12 and 18003 missed 13. These overlaps do not isolate a name effect. Each query contributes to two names, exposure was not randomized independently of identity, and the earliest observed advantage is not the time of acquisition.

**B · Rebalance the 161 permitted query pairs.** Resampling changed 9,149 of 50,000 comparison slots per pass. Frequencies went from 88–749 to 310–311. Distinct comparison inputs with targets fell from 44,251 to 35,143. All 70,000 familiar rows and 5,000 single assertions stayed in place. B gained five net pairs over the original, losing ground on two starts. This particular resampling did not yield a consistent gain; it does not rule out other forms of education or broader coverage.

**C · Expose equality inside the reader.** Original practice, plus a learned projection of the 8 × 8 fact-to-query field matches. The categorical interface stays fixed. The reader still learns which matches matter and which answer to produce. This adds 6,144 parameters (260,182 → 266,326), so the comparison cannot separate explicit matching from added capacity. It does not test rebalancing and equality together.

C fixed 189 pairs and broke two versus the original, a net gain of 10.82 percentage points. It got all 576 indirect pairs and all 192 direct reversals right. At 50k, however, equality readers 18002 and 18003 got just 5 and 26 of 64 dimension pairs right. At 200k those scores reached 62 and 64. Both final errors were on 18002, on queries about previously unseen name pairs in the dimension control (age versus weight). The validation-selected policy missed one of the 192 dimension pairs and scored 1,727/1,728 overall. Masks do not identify which member or exact wrong answer caused a pair failure.

## Interpretation limits

These are three seeds on 576 shared assignments, not 1,728 independent worlds. The original comparison uses the same fresh C.3 panels as B and C. All 120 original weight snapshots reproduced their C.2 decay counterparts tensor-for-tensor, despite different evaluation material. No encoder or decoder was called. Direct reversals include a distractor only. The remaining single-assertion groups and all 640 swap groups are protected. **Not a bilingual qualification, interchange test or proof of convergence.** No arm has been promoted. The diagnostic panels are spent.

## Recomputed tables

Early = 50k; final = 200k; selected = best validation macro across 40 checkpoints with NLL then earliest-step tie breaking. Each family total below is out of 192.

### Final 200k comparison pairs

The same 576 paired cases are evaluated for each start. Broken = correct only on the left, fixed = correct only on the right. Both members must be exact.

| Contrast | Seed | Left | Right | Broken | Fixed | Net |
|---|---|---|---|---|---|---|
| original → balanced | 18001 | 495 | 489 | 50 | 44 | -6 |
| original → balanced | 18002 | 558 | 546 | 29 | 17 | -12 |
| original → balanced | 18003 | 486 | 509 | 34 | 57 | 23 |
| original → balanced | All | 1539 | 1544 | 113 | 118 | 5 |
| original → equality | 18001 | 495 | 576 | 0 | 81 | 81 |
| original → equality | 18002 | 558 | 574 | 2 | 18 | 16 |
| original → equality | 18003 | 486 | 576 | 0 | 90 | 90 |
| original → equality | All | 1539 | 1726 | 2 | 189 | 187 |
| balanced → equality | 18001 | 489 | 576 | 0 | 87 | 87 |
| balanced → equality | 18002 | 546 | 574 | 2 | 30 | 28 |
| balanced → equality | 18003 | 509 | 576 | 0 | 67 | 67 |
| balanced → equality | All | 1544 | 1726 | 2 | 184 | 182 |

### Exposure and retention

Exposure counts how many members of each test pair ask about an unordered pair of names queried in comparison practice: both, neither or one. Familiar tasks count individual items.

| Arm | Policy | Pairs / 1728 | Both | Neither | One | Familiar / 2688 |
|---|---|---|---|---|---|---|
| original | early | 1425 | 450/504 | 862/1101 | 113/123 | 2687 |
| original | final | 1539 | 486/504 | 937/1101 | 116/123 | 2688 |
| original | selected | 1534 | 478/504 | 940/1101 | 116/123 | 2687 |
| balanced | early | 1468 | 468/504 | 889/1101 | 111/123 | 2683 |
| balanced | final | 1544 | 477/504 | 949/1101 | 118/123 | 2688 |
| balanced | selected | 1558 | 485/504 | 957/1101 | 116/123 | 2687 |
| equality | early | 1631 | 487/504 | 1021/1101 | 123/123 | 2686 |
| equality | final | 1726 | 504/504 | 1099/1101 | 123/123 | 2688 |
| equality | selected | 1727 | 504/504 | 1100/1101 | 123/123 | 2688 |

### Families at 200k

| Family | original | balanced | equality |
|---|---|---|---|
| conflict | 172 | 179 | 192 |
| dimension | 172 | 182 | 190 |
| direct | 184 | 186 | 192 |
| edge | 161 | 151 | 192 |
| independent | 185 | 184 | 192 |
| mixed | 162 | 161 | 192 |
| reconnect | 153 | 140 | 192 |
| repeat | 174 | 178 | 192 |
| scope | 176 | 183 | 192 |

### Per-fit diagnostics

Direct is out of 64; indirect combines edge, mixed and reconnect out of 192. Both are final confirmation counts. Spread and stability refer to the last ten validation checks. Selected is the locked step; the last column is its confirmation score.

| Fit | Direct | Indirect | Spread (pp) | Stable | Selected | Pairs / 576 |
|---|---|---|---|---|---|---|
| original-18001 | 63 | 137 | 1.56 | no | 115000 | 486 |
| original-18002 | 64 | 190 | 1.95 | no | 190000 | 558 |
| original-18003 | 57 | 149 | 1.66 | no | 120000 | 490 |
| balanced-18001 | 63 | 129 | 2.54 | no | 110000 | 510 |
| balanced-18002 | 61 | 185 | 1.32 | no | 55000 | 544 |
| balanced-18003 | 62 | 138 | 3.42 | no | 150000 | 504 |
| equality-18001 | 64 | 192 | 0.00 | yes | 125000 | 576 |
| equality-18002 | 64 | 192 | 0.10 | yes | 175000 | 575 |
| equality-18003 | 64 | 192 | 0.00 | yes | 115000 | 576 |

### A · Same structure, different names

Each exposure column counts complete pairs out of 256. Broken and fixed describe changing the names from a seen query to an unseen one. Error columns cover only the 384 individual unseen indirect prompts; each should return “not specified.”

| C.2 reader | Step | Seen | Unseen | Broken | Fixed | Named | Conflict | Other |
|---|---|---|---|---|---|---|---|---|
| decay-18001 | 5000 | 141 | 136 | 40 | 35 | 55 | 36 | 0 |
| decay-18001 | 25000 | 188 | 165 | 64 | 41 | 97 | 38 | 2 |
| decay-18001 | 50000 | 196 | 171 | 62 | 37 | 88 | 38 | 0 |
| decay-18001 | 75000 | 182 | 156 | 66 | 40 | 105 | 47 | 1 |
| decay-18001 | 100000 | 147 | 130 | 61 | 44 | 141 | 70 | 0 |
| decay-18001 | 125000 | 206 | 184 | 57 | 35 | 72 | 36 | 0 |
| decay-18001 | 150000 | 212 | 178 | 62 | 28 | 82 | 37 | 0 |
| decay-18001 | 175000 | 211 | 179 | 58 | 26 | 78 | 42 | 0 |
| decay-18001 | 200000 | 224 | 193 | 53 | 22 | 58 | 35 | 0 |
| decay-18002 | 5000 | 193 | 187 | 15 | 9 | 8 | 5 | 0 |
| decay-18002 | 25000 | 246 | 236 | 20 | 10 | 10 | 5 | 0 |
| decay-18002 | 50000 | 252 | 237 | 18 | 3 | 2 | 2 | 0 |
| decay-18002 | 75000 | 248 | 235 | 21 | 8 | 6 | 0 | 0 |
| decay-18002 | 100000 | 252 | 243 | 13 | 4 | 4 | 0 | 0 |
| decay-18002 | 125000 | 250 | 248 | 8 | 6 | 2 | 0 | 0 |
| decay-18002 | 150000 | 254 | 249 | 7 | 2 | 0 | 0 | 0 |
| decay-18002 | 175000 | 251 | 245 | 10 | 4 | 3 | 1 | 0 |
| decay-18002 | 200000 | 254 | 248 | 8 | 2 | 1 | 1 | 0 |
| decay-18003 | 5000 | 114 | 109 | 50 | 45 | 94 | 44 | 0 |
| decay-18003 | 25000 | 215 | 156 | 85 | 26 | 81 | 55 | 0 |
| decay-18003 | 50000 | 181 | 142 | 70 | 31 | 110 | 74 | 0 |
| decay-18003 | 75000 | 189 | 144 | 75 | 30 | 118 | 64 | 0 |
| decay-18003 | 100000 | 202 | 169 | 66 | 33 | 80 | 63 | 1 |
| decay-18003 | 125000 | 203 | 153 | 75 | 25 | 97 | 65 | 1 |
| decay-18003 | 150000 | 192 | 146 | 74 | 28 | 98 | 78 | 0 |
| decay-18003 | 175000 | 218 | 170 | 71 | 23 | 70 | 61 | 0 |
| decay-18003 | 200000 | 235 | 184 | 67 | 16 | 52 | 53 | 0 |

## Resources and verification

Diagnostic A: 90.72 seconds including data preparation, two CPU threads. One Tesla T4 (15,637,086,208 bytes VRAM, 823,707,136 peak Torch allocation), Torch 2.14.1+cu130, CUDA 13.0. Seeds 18001–18003, 200,000 updates per fit, batch 24, nine fits, 1,800,000 total updates. Fitting with validation took 1,020.65 s of 2,400 s; allocation through release 1,352.13 s of 3,600 s. Balance 794.00 → 793.58 compute units with a separate CPU session active, not isolated billing. All 360 weights hash-checked and strictly loaded. Three bundles published, restored and verified; no retries or recovery. Selection locked before confirmation. After release one local CPU readout took 5.94 s (7 s wall of 600 s), two Intel Core i9-10900KF threads, Torch 2.15.0+cpu. No checkpoint resume or replacement.

Recompute the tables from saved observations without any model calls:

```sh
PYTHONPATH=.:src uv run --no-sync python -B -m scripts.ms5c3_tables reports/cognition
```

[Table code](../../scripts/ms5c3_tables.py) · [Verifier](../../scripts/ms5c3_report.py). Replaying masks is not regenerating predictions. Parent `872b0005076fdb42d17c6b259ef7564f6b11bd3d` plus local research source. SHA-256 pins at launch:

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
bfccc200e647baa6915cdbc5666c6d17a247dc8fd51c515a19c8330821a7cea5  scripts/ms5c2_tables.py
1affc155ec28353c715308f6efa820f6767e7e072591835ee67c1a756326a67e  scripts/ms5c3_balance.py
d0d7bb9ab04846e5656f6dc4bfbcb6051293d678e691eff408d33260c3c5be09  scripts/ms5c3_data.py
6bd2d2e7517a85e76ee60d50e8044971e1c71b1f9be46327f835aee03990022a  scripts/ms5c3_prepare.py
7fb31c7180e4d42c36921454148ee43b1eee67dac2f48969d70113eb66e62f6f  scripts/ms5c3_probe.py
2ef8e34bdfada1704002987d0675465fb09b6a0e5e30203b40ced6c966baa2c8  scripts/ms5c3_report.py
a5e101b96bd125c486cd0173eef9d9035934042b21fe6b1afdf053c318ec495c  scripts/ms5c_preflight.py
2d737f941434475dfc63ad14c26f8fc55651b8d82075e6919cd82ed44bab6225  scripts/ms5c_worlds.py
d4a632dfc2856b8529447da0c3ddde60cd95768e420a814598099f903b2c76a2  scripts/train_ms5c1.py
5387be4576943dd7e9d347be575064ecca1946906539344009213c49d0c97e24  scripts/train_ms5c2.py
20723ec252d0f063438b1984e66405156eb95f309654efd61beb7e0c4bbcc43b  scripts/train_ms5c3.py
73077dff0d16cd96c82b4dbb49b654090917a5555ff3e6422286483f0dcf236e  docs/experiments/cognition-ms5c3-probe.md
6c62b8b7efa14f7c1d16f27a2e16130fe22f9a98a2921ab7e1b4e518adae5358  docs/experiments/cognition-ms5c3.md
caf7430833054affd877912d6336977edb932de760092748948ea926154490e0  reports/cognition/ms5c2.json
20770d5a9c239cb9f0dd31826f4947814039dee48a1de7a622b6551df43d83ac  reports/cognition/ms5c3-probe.json
0d8efb8f727431cf64e2a361eb4df2dc98eca57100a3aaee9a1bd2c7c016f0fc  runs/ms5c3/train/balanced.pt
d589fceefb360554361f82585115688ea18701614e855be89558f446be08ce5b  runs/ms5c3/train/balanced.sha256
64c03a047c1889523dd9b0b1261ef26aafab76421e745dbe02f6036ec85311d8  runs/ms5c3/train/manifest.json
7dad507288044c5c2df288c9d363678b1c0aaebf23880490304980813fdea7b6  runs/ms5c3/train/pack.pt
29f6d9fcf552cba14af6a3dfd71f3cfec73010f3171a996ecd8dc026a1fea271  runs/ms5c3/train/pins.json
e0fedb3f831bc0daaf3aeefddc753f7ef6af2d4da9a4890b10a36360b6daa3fc  runs/ms5c3/confirmation.pt
95963c10dea9c7304489793ad7f200b4169a413b52445dedc2d6662529175066  runs/ms5c3/payload.zip
8921c5a7f7c439a65dd2d76cad2933eb66a07dc9bceef7f3807954e7e68cb867  runs/ms5c3/inventory.json
```
