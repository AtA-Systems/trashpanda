# MS5E.2 · Can the proposed tests catch the known shortcuts?

**Yes, on the symbolic schedule.** The distractor shortcut got 99.06% of requests right when given every other decision for free, but failed **all 32 same-object and all 32 same-color groups**. Keep the complete-group gate. This result says nothing about a trained specialist's accuracy or speed.

[Design](../../docs/experiments/cognition-ms5e2.md) · [Preflight scope](../../docs/experiments/cognition-ms5e2-symbolic.md) · [Fixtures](../../scripts/ms5e2_cases.py) · [Runner](../../scripts/ms5e2_symbolic.py) · [Counts, hashes and witnesses](ms5e2-symbolic.json) · [Tests](../../tests/test_ms5e2_symbolic.py)

## What ran

1. **Anonymous schedule.** A 4×8 grid of placeholder keys, unit offsets, both room regimes, both orientations, both focal assignments and reversed order. The [direct evidence oracle](../../scripts/s18b_data.py) agreed with the independently transcribed local decisions and exclusions on all 434,592 symbolic cases. Hits were added as positive evidence for the **returned** key. No real split was drawn. The placeholder grid does not establish room legality, balance or language coverage for future assignments.
2. **Live transport.** One representative per family on the retired E.0b grid. All 13,581 requests through the [actual bounded executor](../../src/trashpanda/cognition/lookup.py) and scripted reference matched expected charges, dispatches, states, payloads and terminal IDs. The two calls saw unchanged event values and masks. Matched English and Spanish word bags agreed. No tokenizer, trained encoder, core or decoder was invoked. Six additional controls preserved a wrong finish, rejected a blank, an invalid suffix and a repeated lookup, and executed both wrong arguments literally despite deliberately correct terminal guesses. This is not 434,592 live calls.

| Family | Anonymous groups | Requests per group | Symbolic requests | Live representative |
|---|---:|---:|---:|---:|
| Same object | 32 | 4,768 | 152,576 | 4,768 |
| Same color | 32 | 4,768 | 152,576 | 4,768 |
| Absent | 32 | 4,032 | 129,024 | 4,032 |
| Bare | 32 | 13 | 416 | 13 |

The unexpanded schedule has 16,384 local decisions and 20,512 lookup decisions. Store crossings expand these to 32,768 immediate finishes and 401,824 lookups. Consequently **92.46%** of expanded requests require calls. Do not mistake that frequency for the desired training distribution. A conforming two-turn specialist would make 836,416 cognitive invocations per snapshot or 100,369,920 across the proposed 120 validations. These are accounting projections, not measured learned-model work. A failing policy can change the number of turns.

## Failure tests

For each restricted rule, replace only the specified decision and grant otherwise correct behavior. A wrong request fails even if the final room is correct. These are deterministic counterfactual error counts, not eleven additional model runs. To miss a ≥31/32 gate, a rule must lose at least two groups in **one** family. Every rule lost all 32 groups in at least one family.

| Rule | Wrong expanded requests | Families losing every group |
|---|---:|---|
| Always call | 32,768 | Both switch families |
| Never call | 401,824 | All four |
| Skip calls on mention | 272,384 | Both switch families |
| Finish iff one queried negative | 107,520 | Both switch families |
| Local conflict iff a queried room repeats | 4,096 | Both switch families |
| Match only object / only color | 149,632 each | All four |
| Copy every hit | 322,816 | All four |
| Reject any passage room if mentioned | 5,120 | Both switch families |
| Infer X's exclusion as the opposite of Z's | 4,096 | Both switch families |
| Wrong argument with correct final answer | 401,824 | All four |

In every switch group, opposite first actions shared the same value of each of eight restricted features considered separately: fact count, negative count, query occurrence positions, component degree, query role, color, ordered key geometry and sign-by-room histogram. A deterministic policy restricted to one such feature cannot pass the group. This does not eliminate arbitrary combinations of cues. Fixed copying of the query fields supplies all 401,824 required argument pairs; the experiment cannot establish flexible argument selection.

**Binding contrast.** For X's one-negative C query and matching hits P or N, each of eight cells occurred 1,024 times. If X excludes the returned room, every result is conflict; otherwise every result is the returned room. Moving just Z's negative never changes the answer. The two diagonal cells expose the opposite-Z shortcut; retaining only the bag-matched off-diagonal twins would miss it. Repeated versions are not independent observations.

## Reproduction and boundary

Local x86_64 CPU, Python 3.12.3, Torch 2.15.0+cpu, one Torch thread, fixed enumeration without random seeds or sampling. Initial full CLI 12.722 s wall including imports; no recovery. Receipt SHA-256 `c189abecc335285d1fe2557b214c90a80ebbcdcd5e8a3419560707e5e498843d`. Recompute and compare without overwriting the receipt:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m scripts.ms5e2_symbolic
uv run --no-sync python -B -m pytest -q tests/test_ms5e2_symbolic.py
```

No learned throughput estimate, checkpoint selection, reservation or new model evidence. Still open: separately approved frozen-language tests on retired material including tokenizer bags and the 1/2/3 structures, concrete assignment audits, specialist shape and isolation checks, and a real cost benchmark. A failure of any future gate requires review, not filtering.
