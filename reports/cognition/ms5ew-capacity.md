# MS5E.W0 · What counts as a new tool-use case?

[Design review](../../docs/experiments/cognition-ms5ew.md) · [Inventory lock](../../docs/experiments/cognition-ms5ew0.md) · [Code](../../scripts/ms5ew_capacity.py) · [Receipt](ms5ew-capacity.json) · [Tests](../../tests/test_ms5ew_capacity.py) · [Independent checks](../../tests/test_replay_ms5ew_capacity.py)

**Enough capacity for new color-and-room combinations, not for new triples.** The original 32 nominal groups in each family collapse to eight once object renamings and fact permutations are joined. The expanded anonymous design gives **128 disjoint components per non-bare family**. It can accommodate three balanced collections of 32 without any shared normalized inputs between them. Bare queries remain eight controls, not 32 novel tests. No collection was drawn or reserved. This result does not reopen the [failed E.2 gate](ms5e2-language.md).

## What the inventory checks

This is a count of anonymous possibilities, not a data split or an evaluation of learned behavior. An item is an object handle plus a color. Renaming the handles can change the literal input while preserving every object equality. The proposed specialist has no learned object embedding, so such a change is a poor test of generalization. Room and color IDs stay visible and are **not** treated as interchangeable.

For example, `lookup A/blue` and `lookup B/blue` on empty passages reduce to the same question about handle 0. A hit for a different object in blue must remain distinguishable from a matching hit. The reducer therefore carries the initial handle mapping into the second input, including unseen handles, and distinguishes a miss. Neither a hidden store ID nor a desired answer can separate two initial inputs. The receipt includes concrete collisions in `aliases`.

A group includes the entire intervention schedule, not a single request. Two groups sharing even one normalized initial input must stay together. We collapse both handle renaming and fact permutations for this check, even though pointer positions remain visible. This is a conservative holdout rule, not a claim that a trained implementation will be permutation invariant. Returned inputs include their unchanged initial facts and question, so they cannot bridge components already disjoint on initial inputs.

## Why the count can be checked without creating splits

The three passage keys form an L: one object has two colors, and one color occurs on both objects. After object renaming only the repeated color and the other color identify this unordered triple. There are at most 8 × 7 = **56** such triples in the entire L geometry, before considering rooms. No arrangement could supply even one family with three sets of 32 globally distinct L triples. More rendered sentences, store versions or anonymous names cannot raise this limit.

In the locked candidate universe the offset from the repeated color to the other color, modulo eight, is 1 or 3 for same-object, 2 or 6 for same-color, and 7 or 5 for absent. These sets are disjoint. The unordered local room pair identifies a unique cycle start because the permitted forward distances are 1 and 3, never their reverses 7 and 5. Both regimes are kept together. Consequently a different triple or a different cycle start cannot share an initial input after any fact permutation. The [independent check](../../tests/test_replay_ms5ew_capacity.py) reconstructs these invariants from the layouts.

## How much survived normalization?

A component is the smallest set of groups that must stay together under the overlap rule. Counts below apply **separately** to each named family. The baseline is contained in the expansion, not additive.

| Universe and family | Nominal groups | Components after renaming only | After also ignoring order | Distinct triples ignoring rooms |
|---|---:|---:|---:|---:|
| Original, each switch axis or absent | 32 | 24 | 8 | 8 |
| Expanded, each switch axis or absent | 512 | 384 | 128 | 16 |
| Bare in either | 32 | 8 | 8 | — |

No literal input was shared across groups. In the original non-bare rotation, renaming alone leaves 16 singletons and eight pairs per family. Fact order still distinguished some rotations. Under the stricter check every component contained exactly four groups with identical sets of normalized inputs, both initial and returned. This explains why a fresh handle or different rendering would overstate the available evidence.

Expanded input counts below show **initial / returned** separately. Returned signatures include the initial wire. Version-expanded execution counts are larger and are not used as denominators for novelty.

| Family | Literal | Renamed, ordered | Renamed, unordered |
|---|---:|---:|---:|
| Same object | 245,760 / 2,179,072 | 184,320 / 1,634,304 | 18,432 / 155,648 |
| Same color | 245,760 / 2,179,072 | 184,320 / 1,634,304 | 18,432 / 155,648 |
| Absent | 98,304 / 2,064,384 | 73,728 / 1,548,288 | 7,168 / 150,528 |
| Bare | 32 / 416 | 8 / 104 | 8 / 104 |

**Balance proof.** Each non-bare family has two color geometries × eight relative room offsets. Each of these 16 sets contains eight components generated by translating the color and room start together around their cycles. Within each set, the query colors, fact colors, fact rooms, returned colors and returned rooms were individually uniform. The full role rotations and edits are retained and every component in the family had the same version counts. This is marginal balance, not a guarantee about every interaction.

Four such sets give 32 components. Three collections need twelve sets. Even requiring four different offsets per collection, the available two copies of each of eight offsets suffice: two copies of each of six offsets can fill three collections by omitting a different pair of offsets from each. The copies correspond to different color geometries, not reused inputs. No particular offsets, handles or roles were assigned. Any future generator must check the realized partition, including fault and training streams, before claiming separation. The same normalized triple can appear with a different room start; **this is not a waiver of the original E.2 group exclusion**.

## Controls and cost

The direct evidence oracle agreed on every crossing. Each of the eleven named shortcuts failed at least one request in **every** nominal switch group on each axis. For example, in C with both negative controls on `r0`, a matching hit for the queried key at `r0` conflicts with its exclusion. Inferring the opposite of the distractor's negative instead would accept the hit. See `shortcut_witnesses` and `groups_lost` in the receipt. These are not proofs against all shortcuts. Fixed query-position copying still supplies all 6,422,944 required argument pairs, so the learning question is whether to ask and which evidence to accept.

| Schedule | Requests | Reference lookups | Projected core invocations |
|---|---:|---:|---:|
| Original rotation | 434,592 | 401,824 | 836,416 |
| Entire expanded inventory | 6,947,232 | 6,422,944 | 13,370,176 |
| Illustrative 32 components per non-bare family, all aliases and 32 bare controls | 1,737,120 | 1,606,048 | 3,343,168 |

The illustrative row uses 128 nominal groups per non-bare family, not 32. At 40 validations for each of three starts it would take **401,180,160** cognitive invocations before confirmation and isolation checks. No version or alias was silently removed. These projections assume conforming actions, not measured neural throughput or an approved training budget.

## Decision and reproduction

Proceed only to a scope and cost decision. If whole-triple novelty is mandatory, stop here. If combination novelty is useful, next decide on a cost-capped implementation and throughput preflight before considering a learned study. Keep bare controls explicit. No learned core, bilingual route, interchange or language robustness was tested. No real quartet was touched.

22 December 2026 · local x86_64 CPU (Intel Core i9-10900KF), Python 3.12.3, one thread, deterministic enumeration with no random seeds. Count **102.240 s** of 600 s, excluding imports and file writes. No recovery or retries. Source lock SHA-256 `a13c1b03ab33ec8eb501787b4b30906c7732b14ea2076620833aef3310f3bf7d` (sorted JSON plus newline); receipt SHA-256 `94a0164dde6676c29f4c48b1b47dc873930f85dfa5d924bba4220c9585bf0b4b`. Recompute from the checkout without weights or local tooling:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -B -m scripts.ms5ew_capacity verify
python -B -m pytest -q tests/test_ms5ew_capacity.py tests/test_replay_ms5ew_capacity.py tests/test_ms5e2_symbolic.py
```
