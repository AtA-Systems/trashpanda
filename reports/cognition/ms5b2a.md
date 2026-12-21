# MS5B.2A · Equivalent comparisons can change the number of facts returned

**21 December 2026 · COG-RQ-019.** Both English 18002 encoders returned too many records on **384/384** reconnected three-fact passages phrased entirely with *younger*, versus **0/384** with *older* and reversed arguments. The same encoders read **128/128** two-fact all-younger passages exactly. A failure to understand *younger* in isolation does not explain the result.

## Primary result

| English 18002 | All younger: overcount | Mixed age: overcount | Difference | All younger: gold intact plus extras | All younger: self-link |
|---|---:|---:|---:|---:|---:|
| B | 384/384 | 1,525/2,304 | +33.81 pp | 374/384 | 359/384 |
| C | 384/384 | 117/2,304 | +94.92 pp | 381/384 | 375/384 |

The paired mean difference was **+64.37 percentage points** (descriptive 95% interval +63.78 to +64.93). Both arms were positive. The narrow interval reflects consistency across names, **not** consistency across fits. The large difference between arms on mixed wording is itself a warning against extrapolating from one start.

- **Not specific to reconnection.** All-younger with the original chain and an independent third assertion also produced 384/384 overcounts per target fit. Every order failed. On reconnected age comparisons, changing order alone switched overcount status in 200/512 assignment–mask combinations for B and 75/512 for C.
- **Not uniform repetition alone.** All-heavier produced no overcounts in either target fit. All-lighter produced 83/384 in B and none in C. English C 18003 also overcounted every all-younger triple, but neither English 18001 fit did. The Spanish counterparts did not show that pattern.
- **Counting is insufficient.** Spanish B 18003 missed at least one required record on 164/384 reconnected all-older readings. Only 21 had too few records; the other 143 returned three but not the correct three. A count constraint would not solve that failure.

The wording intervention also exchanges argument positions. It does not identify a particular token, internal mechanism, training shortage or convergence problem. No familiar-task retest or new qualification claim.

### Reconnected triples: too many / too few records

Each uniform column has 384 readings per fit. Each mixed column has 2,304. A correct count alone does not establish a correct reading.

| Arm, start, input | Older | Younger | Age mixed | Heavier | Lighter | Weight mixed |
|---|---:|---:|---:|---:|---:|---:|
| B-18001-en | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| B-18001-es | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| B-18002-en | 0/0 | 384/0 | 1525/0 | 0/0 | 83/0 | 102/0 |
| B-18002-es | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| B-18003-en | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| B-18003-es | 0/21 | 0/0 | 0/3 | 0/0 | 0/0 | 0/0 |
| C-18001-en | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| C-18001-es | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| C-18002-en | 0/0 | 384/0 | 117/0 | 0/0 | 0/0 | 0/0 |
| C-18002-es | 0/0 | 0/0 | 6/0 | 0/0 | 0/0 | 0/0 |
| C-18003-en | 0/0 | 384/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| C-18003-es | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

## What was measured

[Protocol](../../docs/experiments/cognition-ms5b2a.md) · [Generator](../../scripts/ms5b2a_worlds.py) · [Readout and reducer](../../scripts/run_ms5b2a.py) · [Aggregate evidence](ms5b2a.json) · [Decision](../../docs/research/record/COG-J-045.md)

We measured only the **passage encoder**. No question, answer, retrieval, reasoning or inference wrapper was involved. The targets were the exact supplied predicates and roles, ignoring record order but not multiplicity. We retained self-comparisons and extra records as errors.

For each of 64 fresh assignments of five names, use a two-edge chain, that chain with an unrelated assertion, and the reconnected three-edge graph from the previous study. The two three-edge graphs are isomorphic under a name permutation; the latter is a targeted replication, not a new class of reasoning. In each dimension (age, weight), use every combination of forward and inverse predicates with corresponding argument swaps, and every sentence order. Same facts within dimension, different wording. Participant order and lexical choice change together. The two-fact control changes length and participant count as well as the number of facts. Only 64 distinct name assignments, not 159,744 independent observations.

The primary comparison was fixed **after** seeing the MS5B.2 slice but **before** this new panel: English 18002, reconnected graphs, excess-record rate for all-younger minus mixed age wording. For each assignment subtract the mean across 36 mixed variants from the mean across six all-younger variants; average the two arms, then the 64 assignments. Percentile 95% interval from 10,000 paired resamples of those assignments (seed 19006). It describes these fits on this generator. Other cells are descriptive. This diagnostic does not alter any MS5B.2 gate.

`fits` is keyed by the original encoder filenames. Each `counts` cell reports passage counts: `exact`, `missing` (at least one required assertion absent), `surplus_only` (all required assertions plus extras), `over`/`under` (record count), `self_link` (nonblank identical endpoints). The latter three overlap other outcomes. `rewire_age` preserves the per-assignment overcounts for the primary contrast. `order_switches` counts world/mask combinations where reordering alone changed overcount status, with zeros omitted. There are 256 world/mask combinations per dimension for two facts, 512 for three. In both dimensions mixed uses both orientations within the passage, not different types of relation.

## Reproduction boundary

Parent `c7355f8cc812335ccd743d01848387ed70a08aa3` plus these SHA-256 pins recorded before scoring:

```text
80c8e9ce676797c4dfc81c0f73b3690127f3f0b9d4216c4038d0b9c0531723ca  scripts/ms5b2a_worlds.py
bb65c3c5fde29a7882b13f7a478d7f43e760363f4eefe591dafa60d1d7667dcc  scripts/run_ms5b2a.py
91b655af47ba6cf5a5313a008f14dd63822564865c3b213f20bae2147a3e4f33  docs/experiments/cognition-ms5b2a.md
```

Offline verification from the repository root:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m pytest -q tests/*ms5b2a*.py
uv run --no-sync python -B -m scripts.run_ms5b2a verify reports/cognition/ms5b2a.json
```

The verifier checks the [parent measurement file](ms5b2.json), regenerated panel hash, encoder inventory, count invariants, world totals and interval. It does not recreate predictions. Custodians can use `reduce INPUT RAW NEW.json` with the original manifest and retained `receipt.json` and binary grids. For a separately authorized replication, `run INPUT WEIGHTS NEW_RAW` requires the original 18B manifest/tokenizer and 12 pinned MS5B.2 terminal encoders, not shipped here. Both commands are subcommands of `uv run --no-sync python -B -m scripts.run_ms5b2a`. Use new destinations; never select future fits against these worlds.

## Compute and custody

One standard CPU-only Colab runtime (Intel Xeon 2.20 GHz, two Torch threads, Python 3.13.18, Torch 2.14.1+cpu, tokenizers 0.23.3). 152.40 seconds in the runner, 187 seconds from request through termination against a 1,800-second cap. No accelerator, training, retries or recovery. All twelve output hashes verified before release. Local CPU reduction. SHA-256 of uploaded archive `94785a48b38feb60619fa215d2c1a4cd15d001ed53b5b14c652d6b7c154b0616`; returned archive `ac9657b964b536cfe1b9187a1c3099ae7512e426d413cfe8ece3ac6a2b62dfd1`. Panel and individual return hashes are in the aggregate receipt.
