# MS5D · Reader → reasoner → reader

**PASS** — reversible swap on this bounded interface.

Tesla T4: 434.4 s fitting; x86_64: 27.6 s confirmation (two threads). Per seed: 954,668 active parameters (one input encoder, one core, both decoders), 1,323,138 installed bilingually, plus a separate 266,326-parameter spare core. Only the new core was fitted.

Both supplied oracles disagree on exactly 192 positives per split. Direct lookup solves 0/64 indirect reasoning pairs per family. Only the locked selection qualifies.

## Confirmation

Counts are complete assignments /64. R and T require every route. Sides are joint successes /32 by first-member winner position. Q = query-only supplied. Wilson intervals are descriptive percentages, not pooled across starts or routes.

| Seed | Family | T supplied 50k / final / selected | R | T | Joint [95%] | Sides | Q first / pairs | Failed checks |
|---|---|---|---|---|---|---|---|---|
| 18001 | direct | 64 / 64 / 64 | 64 | 64 | 64 [94.34, 100.0] | 32 / 32 | 0 / 0 | — |
| 18001 | independent | 64 / 64 / 64 | 64 | 64 | 64 [94.34, 100.0] | 32 / 32 | 0 / 0 | — |
| 18001 | edge | 63 / 64 / 64 | 64 | 64 | 64 [94.34, 100.0] | 32 / 32 | 0 / 0 | — |
| 18001 | mixed | 64 / 64 / 64 | 64 | 64 | 64 [94.34, 100.0] | 32 / 32 | 0 / 0 | — |
| 18001 | reconnect | 62 / 62 / 62 | 64 | 62 | 62 [89.3, 99.14] | 30 / 32 | 0 / 0 | — |
| 18002 | direct | 64 / 64 / 64 | 64 | 64 | 64 [94.34, 100.0] | 32 / 32 | 0 / 0 | — |
| 18002 | independent | 64 / 64 / 64 | 64 | 64 | 64 [94.34, 100.0] | 32 / 32 | 0 / 0 | — |
| 18002 | edge | 64 / 64 / 64 | 64 | 64 | 64 [94.34, 100.0] | 32 / 32 | 0 / 0 | — |
| 18002 | mixed | 64 / 64 / 64 | 64 | 64 | 64 [94.34, 100.0] | 32 / 32 | 0 / 0 | — |
| 18002 | reconnect | 64 / 64 / 64 | 64 | 64 | 64 [94.34, 100.0] | 32 / 32 | 0 / 0 | — |
| 18003 | direct | 60 / 64 / 64 | 64 | 64 | 64 [94.34, 100.0] | 32 / 32 | 0 / 0 | — |
| 18003 | independent | 63 / 64 / 64 | 64 | 64 | 64 [94.34, 100.0] | 32 / 32 | 0 / 0 | — |
| 18003 | edge | 62 / 64 / 64 | 64 | 64 | 64 [94.34, 100.0] | 32 / 32 | 0 / 0 | — |
| 18003 | mixed | 64 / 64 / 64 | 64 | 64 | 64 [94.34, 100.0] | 32 / 32 | 0 / 0 | — |
| 18003 | reconnect | 59 / 60 / 62 | 64 | 62 | 62 [89.3, 99.14] | 32 / 30 | 0 / 0 | — |

## Where joint assignments first fail

Mutually exclusive losses out of 64, requiring both cores at each successive stage. The final column counts supplied-meaning decoder errors by target (English / Spanish, each /128).

| Seed | Family | Supplied | Predicted fields | Generated text | Decoder R; T |
|---|---|---|---|---|---|
| 18001 | direct | 0 | 0 | 0 | 0 / 0; 0 / 0 |
| 18001 | independent | 0 | 0 | 0 | 0 / 0; 0 / 0 |
| 18001 | edge | 0 | 0 | 0 | 0 / 0; 0 / 0 |
| 18001 | mixed | 0 | 0 | 0 | 0 / 0; 0 / 0 |
| 18001 | reconnect | 2 | 0 | 0 | 0 / 0; 0 / 0 |
| 18002 | direct | 0 | 0 | 0 | 0 / 0; 0 / 0 |
| 18002 | independent | 0 | 0 | 0 | 0 / 0; 0 / 0 |
| 18002 | edge | 0 | 0 | 0 | 0 / 0; 0 / 0 |
| 18002 | mixed | 0 | 0 | 0 | 0 / 0; 0 / 0 |
| 18002 | reconnect | 0 | 0 | 0 | 0 / 0; 0 / 0 |
| 18003 | direct | 0 | 0 | 0 | 0 / 0; 0 / 0 |
| 18003 | independent | 0 | 0 | 0 | 0 / 0; 0 / 0 |
| 18003 | edge | 0 | 0 | 0 | 0 / 0; 0 / 0 |
| 18003 | mixed | 0 | 0 | 0 | 0 / 0; 0 / 0 |
| 18003 | reconnect | 2 | 0 | 0 | 0 / 0; 0 / 0 |

## Premise deletion

AB and BC: missing / winner→missing out of 64 (diagnostic only). DE: retained winners /64 (gate ≥52).

| Seed | Family | AB | BC | DE |
|---|---|---|---|---|
| 18001 | edge | 64 / 64 | 64 / 64 | — |
| 18001 | mixed | 64 / 64 | 64 / 64 | — |
| 18001 | reconnect | 58 / 58 | 57 / 57 | 64 |
| 18002 | edge | 64 / 64 | 64 / 64 | — |
| 18002 | mixed | 64 / 64 | 64 / 64 | — |
| 18002 | reconnect | 64 / 64 | 64 / 64 | 64 |
| 18003 | edge | 64 / 64 | 64 / 64 | — |
| 18003 | mixed | 64 / 64 | 64 / 64 | — |
| 18003 | reconnect | 63 / 63 | 63 / 63 | 64 |

## Validation

Late stability (155–200k) is descriptive, not evidence of convergence. Counts are supplied complete pairs across five equal-sized families.

- 18001: 50k / final / selected: 315 / 320 / 320 of 320. Selected 200000; 14 macro leaders; final trails by 0/320; late range 0.000 pp, largest family range 0 pairs; stable: True.
- 18002: 50k / final / selected: 320 / 320 / 320 of 320. Selected 170000; 30 macro leaders; final trails by 0/320; late range 0.000 pp, largest family range 0 pairs; stable: True.
- 18003: 50k / final / selected: 309 / 316 / 320 of 320. Selected 105000; 1 macro leaders; final trails by 4/320; late range 0.000 pp, largest family range 0 pairs; stable: True.

The companion JSON retains masks, route errors, wrong installations, decoder and field controls, paired changes, practice summaries and exposure tables including zero cells. Exposure keys count safe or actually asserted bridges (0–2), crossed with query practice. These are not randomized strata. Query-only first-member constant-side reference: 32/64. No inference beyond these templates.
