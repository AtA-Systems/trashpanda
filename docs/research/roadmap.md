# Research roadmap

Can a modular architecture preserve useful quality while lowering or controlling cost? The programme studies components that can be trained, swapped and run independently under bounded resources. English and Spanish are a controlled interface test for that architectural question, not the model objective.

These are provisional experiment records; no reviewed or published findings are reported here.

**[MS9 · Harness-Assisted Intelligence](milestones/ms09.md)** and **[MS10 · Repository-Derived Software Engineering Curriculum](milestones/ms10.md)** are defined. MS9 keeps model weights fixed to isolate harness effects; MS10 isolates the effect of the training curriculum. Neither milestone authorizes a study or compute.

**[MS8 closed](record/COG-J-219.md) · 29 December 2026.** The [campaign summary](milestones/ms08.md#campaign-summary) distinguishes task-specific gains on one T4 from the unproven goal of a general architectural advantage.

[MS7 closed](record/COG-J-112.md) on 24 December 2026. The English Wikipedia application demonstrated evidence retrieval on a fixed snapshot. [Public models and data](reproduce.md#ms7-public-artifacts) and [two tutorials](../../examples/README.md) are available.

## Milestones

| Stage | Research question | Current boundary |
| --- | --- | --- |
| [MS1 · Prototype](milestones/ms01.md) | Can independently trained modules compose through an interface, and how does that compare with a causal baseline? | Components exchanged on controlled tasks; no general quality or cost advantage was established. |
| [MS2 · Shared-core integration](milestones/ms02.md) | Can independently trained English and Spanish interface components share one core and be swapped individually? | Familiar templates worked; changed wording and first-attempt reliability remain open. |
| [MS3 · Independent scaling](milestones/ms03.md) | Can components be scaled and assembled without joint retraining? | Bridge assembled within its selected task scope; this is composition evidence, not a reliability guarantee. |
| [MS4 · Bounded reading](milestones/ms04.md) | Can separately trained language components support a bounded reading interface and switch answer language? | A restricted synthetic reading reference passed; ordinary reading remains untested. |
| [MS5 · Core interchange](milestones/ms05.md) | Can replacing the core change the operation behind fixed language components? | Closed. Reading/two-hop interchange qualified. The tool handoff passed on retired keys. Conversation stopped at the language interface. |
| [MS6 · Real-world language acquisition](milestones/ms06.md) | Can independently trained language components carry unfamiliar questions, prose and answers? | Closed for English whole-reader interchange on supplied prose. [S2K](record/COG-EXP-020S2K.md) documents differing capabilities and costs. |
| [MS7 · Wikipedia retrieval](milestones/ms07.md) | Can a small core find the evidence it needs through Wikipedia? | [Closed on the offline demonstration](record/COG-J-112.md). Live retrieval remains untested. |
| [MS8 · Public benchmarks](milestones/ms08.md) | Can component exchange or selective training deliver a competitive advantage on one T4? | Closed as exploratory. Gains depended on task and initialization; no general advantage demonstrated. |
| [MS9 · Harness-Assisted Intelligence](milestones/ms09.md) | Can a purpose-built harness improve verified engineering performance without changing weights and compete with larger models under matched budgets? | Defined; no experiments have run. |
| [MS10 · Repository-Derived Software Engineering Curriculum](milestones/ms10.md) | Can verified repository-derived training data improve transfer over conventional instruction tuning under matched budgets? | Defined; the source pool is not a verified curriculum. |

## What comes next

Define separate protocols: a fixed-weight harness comparison for MS9 and a matched-budget curriculum comparison for MS10. Evaluate the two together to test complementarity without attributing a harness gain to training or a training gain to the harness.

[MS6](milestones/ms06.md) supplied a passage. [MS7](milestones/ms07.md) added retrieval and passage selection. Its routing failures are open research questions, not a commitment to another milestone.

The [MS5 handoff](ms5.md#start-the-next-session-here) preserves the locked components, failed checks and spent panels. The transition does not authorize data acquisition, training, allocation or unsealing.

## The Closet Computer Test

Imagine a developer asking questions in Portuguese, working in Rust and Python, with one desktop in the closet. Could it handle the work as well as a contemporary hosted frontier model? This is a proposed future evaluation, **not** a benchmark result or a claim about the present prototype.

Before testing, specify hardware, held-out repositories, task sampling, tool access, latency requirements, acceptable quality gap and uncertainty analysis. Include debugging, feature work and tests. Compare a dated frontier baseline and a smaller non-modular system under equivalent conditions. Count the whole local system, including retrieval and tools. No remote model calls for the desktop candidate.

Publish outcomes per task and language with failures, latency, peak RAM and VRAM, active and installed parameters, training data and compute when known. Leave undisclosed quantities unknown. A win on a narrow reading task is a waypoint, not a coding result.
