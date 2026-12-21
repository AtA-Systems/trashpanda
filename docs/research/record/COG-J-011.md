# Journal 011 · The right destination for the wrong question

[COG-J-011 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

2026-12-14 · COG-MS-002 · COG-RQ-006 · [Previous decision](COG-J-010.md) · [Experiment 12B and evidence](COG-EXP-012B.md) · [Discussion #86](https://github.com/AtA-Systems/trashpanda/discussions/86)

**Why we asked.** Experiment 12 showed a large input gap. One interpretation was that the core already worked well enough and only the encoder needed repair. But a graph with one endpoint cannot tell us whether the system followed the requested path. We needed both a way to inspect incoming facts and a way to ask whether changing the request changed the answer.

**What changed our view.** A readout that recovered nearly every structured field often failed to reconstruct English and Spanish facts even when we ignored their order. Supplying the correct rows helped in some positions and hurt in others. More importantly, removing the text encoder entirely did not solve the fork test: changing only the last requested label produced two correct answers in 20 of 576 repeated comparisons. High chain accuracy is not a reliable proxy for using the query.

**What we are not concluding.** This does not refute modularity, prove a particular shortcut, or show that one joint model would solve the problem. The core saw unfamiliar branching, the interface mixes queries and facts, and a supervised field readout need not recover every useful signal. Nor do these toy results quantify the cost of adding a real language. The variable results remain a separate warning against treating the structured path as an oracle.

**Proposed decision for Experiment 13.** Keep the integrated language POC as the objective. Require two independently measurable behaviors before interpreting aggregate answer scores:

1. For each language, recover intact role-bound facts and a distinct query across new wording and lengths. Compare an explicit fact/query interface against the current mixed slots; record the extra supervision and parameters. Check answer generation separately.
2. With the same core, use matched questions whose answers must differ. Include branches during training, withhold new worlds and combinations, and reuse labels across branches so the last label alone cannot identify the answer. Add variable programs where changing only the requested variable changes the correct result. Report both-correct as well as per-answer accuracy with structured and language inputs.

Do not tune on 12B worlds. If structured pairs fail, investigate task coverage and the core's use of the query before blaming language. If structured pairs pass but language pairs fail despite faithful readouts, revisit representation compatibility. Defer scaling, learned deliberation and another decoder until their corresponding controls indicate a need. This is a proposal, not a frozen plan or training authorization.
