# Journal 031 · Matched compute helped S; two Spanish encoder swaps failed

[COG-J-031 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

2026-12-17 UTC · COG-MS-002 · COG-RQ-013, 003, 002, 006 · [Follows 030](COG-J-030.md) · [Experiment 14](COG-EXP-014.md) · [#101](https://github.com/AtA-Systems/trashpanda/issues/101) · [Full evidence, curves and reproduction](https://github.com/AtA-Systems/trashpanda-research/blob/2596f0ba5e091f7cecaa660123e42ed57a67a2b2/reports/cognition/e14pc/README.md)

**Held-out decisions.** S passed engineering floors at matched compute (C), failed at matched exposure (P). Neither comparison established competitiveness or inferiority. Five paired seeds and the frozen family-wise intervals (148.78 pp half-width before clipping) cannot resolve the margins. All 60 main jobs and 20 fresh component fits were sealed before the 50 main and five replacement scores. No repeated claims. T4 released at 02:31:07 UTC, zero assignments verified.

| Branching paired / all-four, % | S | J | J0 | M | M+ |
|---|---:|---:|---:|---:|---:|
| C · primary | 99.83 / 99.74 | 0.82 / 0.01 | 0.41 / 0.00 | 6.96 / 4.53 | 71.47 / 64.08 |
| P · secondary | 0.83 / 0.20 | 1.03 / 0.07 | 0.43 / 0.02 | 1.58 / 0.78 | 45.84 / 35.03 |

The C advantage was consistency at a cap, not demonstrated savings at equal quality. S reached sustained validation floors in five runs, M+ in two; in both shared successes M+ reached them at lower estimated training FLOPs. At P, charging the prefix, S actually used slightly more estimated compute than M+. M+ also had lower measured inference latency. The endpoints differ in optimization horizon, not just exposure. No universal cost or language conclusion.

**14D failed.** Incumbent gates passed. Swapping the Spanish encoder on parents 14000 and 14002 broke 94–119 previously correct pairs per 256 worlds in each branching task/output direction. Five-parent break rates of 16.56–16.80% exceeded 2%. English encoder and either decoder replacements broke at most one pair per cell. Neither control task lost a paired success. The two outliers also had high local losses. That association is not a validated filter; each language/role had only one fresh fit per parent. These results do not establish universal interchangeability, nor a Spanish-specific cause.

**Next decision:** review M2 scope before any extension. Revisit refit variability vs partner dependence in [13E](COG-EXP-013E.md), and distinct worlds vs repetition under [COG-RQ-016](https://github.com/AtA-Systems/trashpanda/discussions/103). Preserve the failures; no selective replacements, retuning or additional scoring on this panel. Familiar Template 0 only. No new work or compute authorized.
