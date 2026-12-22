# Cognition research question register

[Historical context](../history.md) · [Current brief](../../start-here.md)

## MS5 · Closed milestone, partially answered questions

| ID | Question | Next decision |
|---|---|---|
| COG-RQ-019 | Can independently trained reading, reasoning, tool-use and conversation cores reuse one frozen set of bilingual language components? | [Decision 068](COG-J-068.md) closes MS5. [Reasoning](COG-J-053.md) qualified; [tool use](COG-J-064.md) passed a bounded handoff; [conversation](COG-J-067.md) stopped before fitting. |
| COG-RQ-018 | How much linguistic experience does an independent reader need? | [18Z follow-up](COG-J-038.md) · [Deferred through MS4](COG-J-039.md). Reconsider [natural, synthetic and combined education](../language-acquisition.md) against concrete MS5 requirements. Separate word exposure from novel constructions. |

## Current and planned milestones

| ID | Question | Next decision |
|---|---|---|
| COG-RQ-025 | Can independently trained language components support grounded answers to natural questions about unfamiliar real prose? | [MS6](../milestones/ms06.md) · Separate language and evidence use from search. |
| COG-RQ-026 | Can a small core retrieve Wikipedia evidence and answer with verifiable citations behind frozen language components? | [MS7](../milestones/ms07.md) · Compare retrieval with supplied passages. |

## Earlier reviews

**MS2 review:** [Journal 032](COG-J-032.md) · [MS2 results](COG-MS-002-Results.md). Successful single swaps demonstrated; reliable repeated manufacture remains open. Deferred triggers below remain in effect.

**At the M1 → M2 review:** start with interface fidelity. Keep 10E and memory on record rather than making them prerequisites. These are questions, not assigned work. Search by permanent ID and link any new evidence or counterargument in [Discussions](https://github.com/AtA-Systems/trashpanda/discussions/85).

## Matched-resource comparison · unresolved

| ID | Question | Evidence and next test |
|---|---|---|
| COG-RQ-013 | How do separate training, joint training and a monolithic model compare on generated multi-task answers? | The [original comparison](COG-J-002.md) mixed tasks and memory access. [Experiment 14](COG-EXP-014.md) v2 adds a supervised monolith to the answer-only controls. [14A complete · Journal 029](COG-J-029.md) · [Confirmation preflight #101](https://github.com/AtA-Systems/trashpanda/issues/101). [Journal 031](COG-J-031.md): observed ordering reversed by budget. Neither endpoint resolved non-inferiority. Revisit with a prospective precision design only if needed. [Journal 023](COG-J-023.md). [Journal 022](COG-J-022.md). Deferred follow-up: COG-RQ-016. |

## Partially answered

| ID | Question | What remains unresolved? |
|---|---|---|
| COG-RQ-001 | Can independently trained components communicate through tensors? | [1–6](COG-J-004.md) support shared contracts. Revisit alignment if new partners fail despite matching shapes. |
| COG-RQ-002 | Can the core reason independently of the language? | [7–9](COG-J-005.md) isolate processing on supplied structures. [13D](COG-EXP-013D.md) retained paired accuracy across languages on familiar wording, not on the alternate template. Separate task-noun removal from order changes before claiming transfer. |
| COG-RQ-003 | Can we replace modules without retraining their partners? | [Earlier swaps](COG-J-003.md) used simpler tasks. [13D](COG-EXP-013D.md) demonstrated integration. [Experiment 14](COG-EXP-014.md) [Journal 031](COG-J-031.md): 14D failed on two Spanish encoder replacements; English encoder and decoder swaps stayed within the observed limits. [Journal 032](COG-J-032.md): 14F failed on an English encoder. Individual exchanges worked, but not every first attempt. Revisit repeated refits and double swaps in M3 via [13E](COG-EXP-013E.md) ([Journal 021](COG-J-021.md)). |
| COG-RQ-004 | Can the core decide how long to run? | [10B–10C](COG-J-006.md) demonstrated stopping on bounded tasks. Reprioritize [#82](https://github.com/AtA-Systems/trashpanda/issues/82) as a priority if extra steps help integrated quality. |
| COG-RQ-006 | How much meaning is lost at each language boundary? | [12](COG-EXP-012.md) found an input gap. [12B](COG-EXP-012B.md) found broken facts and weak query sensitivity even with structured input. [13A](COG-EXP-013A.md) improved structured lookup but not reliable traversal. [13B](COG-EXP-013B.md) found separate slots alone did not help graph choices. [13C2](COG-EXP-013C2.md) did not resolve branching by widening the wire. [13B2](COG-EXP-013B2.md) supplies a reliable structured control at 10,000 updates. [13D](COG-EXP-013D.md) lost ≤1.82 points on familiar composed paths; reordered wording broke encoding even with the original decoder. [Discussion](https://github.com/AtA-Systems/trashpanda/discussions/96). |
| COG-RQ-007 | Can a new language inherit an unseen task? | [15](COG-EXP-015.md) failed the joint test despite primitive accuracy. A direct control failed too. Require a working direct path before attributing the loss to composition. |
| COG-RQ-008 | Can individual components scale independently? | [16A–D](COG-J-033.md) demonstrated bounded composition. [18Z](COG-J-037.md) found gains from width at selected checkpoints but not at equal counted work. Reliable repeated manufacture remains open. |

## Deferred — review at the next milestone transition

| ID | Question | Why wait? What would reopen it? |
|---|---|---|
| COG-RQ-020 | Can a frozen core follow tool descriptions across multiple familiar tools, then use unseen tool families without retraining? | After MS5, separate mastery of schema-guided calls from transfer to held-out APIs. Compare informative and scrambled descriptions with identical permissions and budgets. The [MS5 known-tool probe](../ms5.md#external-knowledge-through-one-known-tool) cannot establish either. Unlike COG-RQ-012 this asks about constructing calls, not predictive control. |
| COG-RQ-024 | When do encoders invent extra records, and when does that change a decision to seek evidence? | [Paper candidate](../../../reports/cognition/ms5e0-review.md). Vary task-specific count exposure independently of language, length and polarity. Separate predicate activation, valid false facts, symbolic lookup errors and actual policy behavior. The [follow-up](../../../reports/cognition/ms5e0b.md) exposed English errors too. Compare separately with [sign substitutions at constant record count](../../../reports/cognition/ms5e2-forensics.md); matched endings distinguish earlier context, not a common mechanism. The [controlled diagnostic](../../../reports/cognition/ms5e2-context.md) found position-sensitive sign, place and object errors. Track displaced facts as well as the moving target. Replicate on new materials and starts before attributing a mechanism. |
| COG-RQ-023 | Does the comparison core compose relations beyond the practiced templates? | After [MS5D](COG-J-053.md), distinguish path composition from endpoint roles plus shared-neighbor checks using fresh groups, independently inverted hops, altered distractors and longer paths. Verify supplied fields separately from language transfer. Not an MS5 prerequisite. |
| COG-RQ-022 | Can a frozen bilingual interface bind unfamiliar names to temporary identities, preserve distinct references and return the correct surface name without adding a learned concept per person? | After MS5, compare dynamic binding against the [fixed 34-identity interface](../../../reports/cognition/ms5c4-inventory.md). Hold out names and combinations; test renaming, collisions, repeated mentions, cross-language answers and restoration. Distinguish external alias substitution from learned binding. Not a prerequisite for MS5. |
| COG-RQ-021 | Can a shared encoder preserve references across sentences while composing independently expressed facts? | Beyond the [MS5B.1 segmentation check](../../experiments/cognition-ms5b1.md), compare contextual and whole-passage encoding with matched boundary information, exposure and cost. Reopen for cross-sentence references or corrections, not as an MS5 architecture requirement. |
| COG-RQ-005 | Can the core learn when to simulate an action and how far ahead to look? | [10D](COG-J-007.md) supplied the filtering rule. **10E** waits until inference cost or loops constrain the integrated POC. |
| COG-RQ-012 | Does predictive control transfer to unfamiliar tools? | [10D](COG-J-007.md) reused the 10C benchmark. Revisit with new tools, uncertain outcomes and useful state revisits before claiming transfer. |
| COG-RQ-014 | Can the core decide when to retrieve evidence and use it correctly? | [M1](COG-J-002.md) made no memory reads. Persistent memory is outside M2; revisit [#80](https://github.com/AtA-Systems/trashpanda/issues/80) if a use case requires durable updates rather than stateless tools. |
| COG-RQ-015 | Does a learned traversal operation transfer beyond training depth? | [13B2](COG-EXP-013B2.md) showed a three-hop drop, but graph size and prefix changed too. Defer until longer reasoning is a milestone requirement or integration fails by depth. Then isolate size, occupied positions, depth and supervision before changing recurrence. [016](COG-J-016.md) |
| COG-RQ-016 | Does separately trained S need more distinct training examples than M+, or more passes over the same examples? | [Experiment 14](COG-EXP-014.md) (COG-RQ-013) matches presentations or compute, not data diversity. Not needed for the M2 integration decision. Still deferred after M2 review; revisit when the trade-off would affect resource choices. Vary distinct worlds and repetitions, control schedule effects and measure compute to common quality across seeds. [Discussion #103](https://github.com/AtA-Systems/trashpanda/discussions/103) |
| COG-RQ-017 | Why do encoder errors concentrate in one latent row? | [Mechanism note](../../../historical/docs/experiments/cognition-localized-slot-failure.md) · [Journal 032](COG-J-032.md). Payload causality is not optimizer causality. Defer until bounded training still leaves costly failures or scaling changes their frequency. |

## Unexplored — candidates, not commitments

| ID | Question | When would it become testable? |
|---|---|---|
| COG-RQ-009 | Can a shared core support independently developed domain interfaces? | When two domains can supply comparable tasks, measure both specialization and interference. |
| COG-RQ-010 | Can unrelated organizations implement compatible components from a specification alone? | After a versioned contract exists, run a blind exchange with no shared training code. [Connections](Research-Connections.md) |
| COG-RQ-011 | Can low-resource languages require fewer task examples? | With a data partner and credible multilingual baselines, vary data volume separately from model size. [Use case](https://github.com/AtA-Systems/trashpanda/discussions/87) |

[Journal](../journal.md) · [Roadmap](Cognition-Roadmap.md) · [Registration conventions](../contribute.md)
