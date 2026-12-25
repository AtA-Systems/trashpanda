# Research roadmap

Can a modular architecture preserve useful quality while lowering or controlling cost? The programme studies components that can be trained, swapped and run independently under bounded resources. English and Spanish are a controlled interface test for that architectural question, not the model objective.

These are provisional experiment records; no reviewed or published findings are reported here.

**[MS7 closed](record/COG-J-112.md) · 24 December 2026.** The English Wikipedia application demonstrated evidence retrieval on a fixed snapshot. [Public models and data](reproduce.md#ms7-public-artifacts) and [two tutorials](../../examples/README.md) are available. [MS8](milestones/ms08.md) investigates component exchange on public benchmarks.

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
| [MS8 · Public benchmarks](milestones/ms08.md) | Can internal components be exchanged on a T4? | Exploratory. |

## What comes next

[MS6](milestones/ms06.md) supplied a passage. [MS7](milestones/ms07.md) added retrieval and passage selection. Its routing failures are open research questions, not a commitment to another milestone.

The [MS5 handoff](ms5.md#start-the-next-session-here) preserves the locked components, failed checks and spent panels. The transition does not authorize data acquisition, training, allocation or unsealing.

## The Closet Computer Test

Imagine a developer asking questions in Portuguese, working in Rust and Python, with one desktop in the closet. Could it handle the work as well as a contemporary hosted frontier model? This is a proposed future evaluation, **not** a benchmark result or a claim about the present prototype.

Before testing, specify hardware, held-out repositories, task sampling, tool access, latency requirements, acceptable quality gap and uncertainty analysis. Include debugging, feature work and tests. Compare a dated frontier baseline and a smaller non-modular system under equivalent conditions. Count the whole local system, including retrieval and tools. No remote model calls for the desktop candidate.

Publish outcomes per task and language with failures, latency, peak RAM and VRAM, active and installed parameters, training data and compute when known. Leave undisclosed quantities unknown. A win on a narrow reading task is a waypoint, not a coding result.
