# MS5B.2B · Longer training clears the encoder gates, but not every checkpoint is stable

**21 December 2026 · COG-RQ-019.** The predeclared validation-selected encoders passed every confirmation gate in both languages and all three starts. So did the 50,000-step endpoints. At 5,000 steps only three of six fits passed. All six 5k state dictionaries matched their original MS5B.2 C tensors exactly. These are comparisons along the same trajectories, not a search for better seeds.

**Duration did most of the work.** Mean joint extraction rose from 94.84% to 99.58% at equal 50k duration. Selecting by validation added 0.38 percentage points to reach 99.96%. English 18002 and 18003 each overcounted all 64 all-younger triples at 5k and none at 50k or selection. These failures did not require new examples, a different architecture, a predicate rule or a record cap to resolve on this panel.

**Plateau did not mean steady performance.** All six fits met the patience criterion at 50k, but only two also met the last-ten-check stability limits. English 18002 reached a first plateau at 28k and improved enough at 34k to reset patience. Spanish 18001 scored 0/64 on validation wording at 40k, then 64/64 at its selected 43k. Spanish 18002 varied by less than one macro point in the final ten checks, yet its combined and note scores ranged over 11 and 10 rows. Cumulative training loss fell from 0.122–0.143 at 5k to 0.013–0.015 at 50k across fits; validation field NLL also ended lower in every fit. Neither average loss nor elapsed updates alone certified stable behavior.

**The remaining boundary is the reader.** Selected encoders preserved the facts and question on 2,304/2,304 comparison-pair readings (384 distinct pairs read by six fits). The deterministic path diagnostic also passed all 2,304. Retention joint extraction was 5,372/5,376; no family, fit or required retention metric lost more than one net item against the original. In contrast, the frozen learned direct reader with those encoders still produced both correct language outputs on **0/1,152** paired readings across edge, reconnect and mixed, where the direct task requires abstention. That paired score alone cannot establish how often the reader abstained. A post hoc check of the hash-verified output logs found neither “not specified” nor “no se especifica” on any of the 2,304 individual indirect readings, with no rejected generations.

The problem also affected **answerable** comparisons. With the selected encoders, both generated languages were correct on both members of only 158/384 direct reversal pairs and 202/384 independent-edit pairs. Deterministic direct lookup on predicted fields succeeded on all 384 in each family and all 1,152 indirect pairs. This isolates a failure downstream of extraction, not its cause: we did not vary core duration, capacity or decoder training. This is not a learned transitivity result. [Decision 046](../../docs/research/record/COG-J-046.md) retains the six selected encoders for a separate reader proposal.

## Confirmation

Joint exact, percent. Equal weights for each of 13 families and each of six fits. Each comparison requires both readings; familiar tasks count individual readings. The three right columns list failed checks, not failed examples.

| Start/input | Selected step | 5k | 50k | Selected | Failed 5k | Failed 50k | Failed selected |
|---|---:|---:|---:|---:|---|---|---|
| 18001-en | 46000 | 98.80 | 99.94 | 100.00 | pass | pass | pass |
| 18001-es | 43000 | 99.40 | 99.70 | 99.94 | pass | pass | pass |
| 18002-en | 46000 | 89.84 | 98.68 | 99.94 | comparisons, wording | pass | pass |
| 18002-es | 50000 | 98.32 | 100.00 | 100.00 | pass | pass | pass |
| 18003-en | 44000 | 86.00 | 99.46 | 99.94 | comparisons, retention, wording | pass | pass |
| 18003-es | 42000 | 96.69 | 99.70 | 99.94 | direct | pass | pass |
| Mean | — | 94.84 | 99.58 | 99.96 | fail | pass | pass |

### Paired differences

| Change | All families (pp) | Comparisons only (pp) | Comparison 95% interval (pp) |
|---|---:|---:|---:|
| early → final | +4.74 | +8.51 | [+7.68, +9.38] |
| early → selected | +5.12 | +9.24 | [+8.46, +10.07] |
| final → selected | +0.38 | +0.74 | [+0.39, +1.13] |

Comparison intervals resample assignments within family, keeping all six fits paired. They do not measure variation across future starts. Selection is per fit, not a common training duration.

### Confirmation by family

| Family | Units | 5k | 50k | Selected | 5k → 50k broken / fixed | 5k → selected broken / fixed |
|---|---:|---:|---:|---:|---:|---:|
| direct | 384 | 381 | 384 | 384 | 0 / 3 | 0 / 3 |
| independent | 384 | 377 | 382 | 384 | 2 / 7 | 0 / 7 |
| edge | 384 | 374 | 382 | 384 | 2 / 10 | 0 / 10 |
| reconnect | 384 | 343 | 378 | 384 | 4 / 39 | 0 / 41 |
| mixed | 384 | 377 | 384 | 384 | 0 / 7 | 0 / 7 |
| wording | 384 | 239 | 377 | 384 | 2 / 140 | 0 / 145 |
| polarity | 768 | 717 | 766 | 766 | 0 / 49 | 1 / 50 |
| roles | 768 | 739 | 762 | 766 | 6 / 29 | 2 / 29 |
| combined | 768 | 764 | 768 | 768 | 0 / 4 | 0 / 4 |
| sense | 768 | 767 | 768 | 768 | 0 / 1 | 0 / 1 |
| note | 768 | 765 | 768 | 768 | 0 / 3 | 0 / 3 |
| day | 768 | 767 | 768 | 768 | 0 / 1 | 0 / 1 |
| action | 768 | 768 | 768 | 768 | 0 / 0 | 0 / 0 |

### Validation trajectories

Scores are macro percentages. The range covers the final ten checks. A stale period is not proof of stability or optimality.

| Fit | 5k | 50k | Selected | First plateau | Stale at 50k | Final status | Range (pp) | Stable |
|---|---:|---:|---:|---:|---:|---|---:|---|
| 18001-en | 99.58 | 99.94 | 100.00 | 22000 | 43 | plateau | 4.81 | no |
| 18001-es | 99.16 | 99.82 | 100.00 | 25000 | 40 | plateau | 0.18 | yes |
| 18002-en | 89.84 | 97.90 | 100.00 | 28000 | 16 | plateau | 2.10 | no |
| 18002-es | 98.92 | 100.00 | 100.00 | 22000 | 43 | plateau | 0.90 | no |
| 18003-en | 86.66 | 98.98 | 100.00 | 27000 | 38 | plateau | 1.32 | no |
| 18003-es | 98.02 | 99.76 | 100.00 | 34000 | 31 | plateau | 0.66 | yes |

Stability covers 41k–50k only: the Spanish 18001 failure at 40k falls just outside it. In table order, 10, 10, 7, 7, 7 and 1 eligible checkpoints respectively achieved perfect validation joint accuracy. The predeclared lower field NLL tie-break therefore determined five selections. This does not establish that those late steps were necessary.

### Wording control

Overcounts on 64 all-younger triples and joint successes on 64 matched younger/older pairs. A correct count need not imply correct premises.

| Fit | 5k over | 50k over | Selected over | 5k pairs | 50k pairs | Selected pairs |
|---|---:|---:|---:|---:|---:|---:|
| 18001-en | 0 | 0 | 0 | 63 | 64 | 64 |
| 18001-es | 0 | 0 | 0 | 64 | 64 | 64 |
| 18002-en | 64 | 0 | 0 | 0 | 60 | 64 |
| 18002-es | 0 | 0 | 0 | 59 | 64 | 64 |
| 18003-en | 64 | 0 | 0 | 0 | 63 | 64 |
| 18003-es | 0 | 0 | 0 | 53 | 62 | 64 |

## Compute and custody

One Tesla T4 (15,637,086,208 bytes VRAM; peak Torch allocation 776,104,448 bytes), Torch 2.14.1+cu130, CUDA 13.0. Fitting including monitoring took 1,318.42 s of a 2,400 s cap; allocation through release 1,526.88 s of 3,600 s. Account balance changed from 795.06 to 794.48 units with another CPU session active, not an isolated cost measurement. Verified all 300 checkpoint hashes and state dictionaries, published with byte read-back in three bundles before release, no retries or recovery. Upload SHA-256 `455b997e370ed43b1763d2e18f554d8d9ad389cb36558bd72c0c399d61dcd408`. Local confirmation after release: two threads, Torch 2.15.0+cpu, 32 s of 600 s. Pre-confirmation aggregate verifier SHA-256 `9bf9a91df61455d6b156a99a44530155e9fbf3ae78a952b0ad89808dd08fd276`.

## Evidence and reproduction

[Protocol](../../docs/experiments/cognition-ms5b2b.md) · [Panels](../../scripts/ms5b2b_data.py) · [Training](../../scripts/train_ms5b2b.py) · [Selection](../../scripts/ms5b2b_report.py) · [Confirmation](../../scripts/ms5b2b_eval.py) · [Counts and trajectories](ms5b2b.json) · [Decision](../../docs/research/record/COG-J-046.md)

Parent `43ed5006d0d4761123edb61480afd5639024bf39`. Frozen SHA-256 before training:

```text
256c64caeb260427da3fd6d4b8baed404ecd76ba9585387ed6ba1d7726ee5451  scripts/train_ms5b2b.py
84286f807400edb1d3c0b0898d93c18d93297dbe70dcf81af2f095838574e448  scripts/ms5b2b_data.py
e3c2c682d4639315856396c44eae768e827774f0cc5d82e68482c59d614dca2d  scripts/ms5b2b_report.py
cc35f2cfc1ce4968541e18969d6c92a427cf58954fd0a41bb0a548d851ef7526  scripts/ms5b2b_eval.py
11df1adc9c21aafeaafdcfed3081d715826ff618dc3be29bac96ac668d29266a  docs/experiments/cognition-ms5b2b.md
```

The training stream, initialization and tokenizer were pinned to [MS5B.2](ms5b2.json). C excludes normalized same-dimension directed two-hop chains, not every syntactically related construction. The same 80,000 examples repeat in the same order ten times. No change to the learning rate or architecture, no new training worlds, no optimizer reset between passes. This tests continued optimization on that stream, not a comparison with alternative curricula. The comparison families use new people groups, while the seven familiar families test retention and can overlap training. No new core was fitted.

For offline verification from the repository root:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m pytest -q tests/*ms5b2b*.py
uv run --no-sync python -B -m scripts.verify_ms5b2b reports/cognition/ms5b2b.json
```

The [verifier](../../scripts/verify_ms5b2b.py) regenerates panel identities and checks the selections, patience, stability, paired counts, gate decisions and assignment intervals. It does not rerun inference or independently recover historical tensor matches. With the retained `raw/`, `weights/` and `out/` directories, supply `--build STUDY_DIR` and a new output filename to recompute the report from logs. Raw checkpoints and grids are not in Git. All scored panels are spent.
