# Journal 017 · Can language interfaces preserve a frozen core’s capabilities?

[COG-J-017 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

> **Revision:** [Latest 13D design and next-session checklist](COG-EXP-013D.md) · [Why the proposal changed](COG-J-018.md). The original proposal follows.

2026-12-15 UTC · Proposal only · COG-EXP-013D · COG-MS-002 · COG-RQ-002, COG-RQ-003, COG-RQ-006 · [Follows 016](COG-J-016.md) · [Discuss](https://github.com/AtA-Systems/trashpanda/discussions/96)

**Decision.** Can we advance to independent replacement (13E) and then the matched comparisons in 14, or must we repair a specific language boundary first? [12](COG-EXP-012.md) found a language-input gap; [12B](COG-EXP-012B.md) showed why correct shapes are insufficient. [13B2](COG-EXP-013B2.md) now supplies a structured reference. These findings motivate the proposal; no 13D results or budget exist.

**Comparison.** Use all three separate-layout terminal checkpoints selected after 13B2. Freeze and hash the core, Anchor, positions, reference decoder and wire. Train fresh English and Spanish encoders independently against structured input slots and fresh decoders independently against answer slots, with no gradients through partners. Do not give text encoders a parser, gold masks or answers at inference. Require genuinely language-specific generated answers; the [historical renderer](https://github.com/AtA-Systems/trashpanda/blob/f90a4261c8c8f9723967ab5fec7432af5340a151/src/trashpanda/cognition/tasks.py) shares entity/value IDs across languages. Score meaning and language form separately. This is controlled language, not an open-domain translation claim.

Cross three inputs (structured, English, Spanish) with three outputs (reference, fresh English, fresh Spanish). Also calibrate new decoders on gold answer slots outside the nine end-to-end conditions. Match new worlds across all paths. Preflight disjointness and finite support, including exclusion of previously scored worlds, before fixing sample sizes. Use lookup, one-hop, both two-hop branches, query and fact interventions, and familiar vs held-out wording. Report per-task paired differences, world intervals and seed spread.

**Provisional margins for discussion, not a frozen protocol.** Require ≥97% structured paired accuracy per task, ≥99% decoder semantic accuracy on reference answer slots, ≥99% language fidelity, ≤5 percentage points integrated paired loss from the structured reference and ≤2 points additional cross-language penalty versus same-input, same-language output. Frozen weights must be identical. These are proposed engineering tolerances for preserving the reference, not universal standards. Agree on denominators, intervals, aggregation, handling of multiple comparisons, stopping, failure and terminal-budget rules before any fitting.

**Exit.** Weak structured control: stop and check comparability. Encoder-only loss: investigate field binding. Decoder-only loss: inspect reference versus actual answer slots. Isolated passes with composition failure: diagnose mismatch across interfaces. Passing all paths supports proposing replacement, not declaring interchangeability. No scaling, depth research, memory, tools or joint fine-tuning here. No implementation, publication of results or compute is authorized by this entry.
