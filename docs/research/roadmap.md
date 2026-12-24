# Research roadmap

Can a modular architecture preserve useful quality while lowering or controlling cost? The programme studies components that can be trained, swapped and run independently under bounded resources. English and Spanish are a controlled interface test for that architectural question, not the model objective.

These are provisional experiment records; no reviewed or published findings are reported here.

**Current stage · [MS6 · real-world language acquisition](milestones/ms06.md)** · 24 December 2026. The [10M continuation stopped early](record/COG-J-085.md). The [pretrained reader screen](record/COG-EXP-020S2D.md) identified candidates for English and Spanish; grounded qualification is still pending. [Decision 068](record/COG-J-068.md) closes MS5 with bounded evidence for core interchange, not a four-core pass.

## Milestones

| Stage | Research question | Current boundary |
| --- | --- | --- |
| [MS1 · Prototype](milestones/ms01.md) | Can independently trained modules compose through an interface, and how does that compare with a causal baseline? | Components exchanged on controlled tasks; no general quality or cost advantage was established. |
| [MS2 · Shared-core integration](milestones/ms02.md) | Can independently trained English and Spanish interface components share one core and be swapped individually? | Familiar templates worked; changed wording and first-attempt reliability remain open. |
| [MS3 · Independent scaling](milestones/ms03.md) | Can components be scaled and assembled without joint retraining? | Bridge assembled within its selected task scope; this is composition evidence, not a reliability guarantee. |
| [MS4 · Bounded reading](milestones/ms04.md) | Can separately trained language components support a bounded reading interface and switch answer language? | A restricted synthetic reading reference passed; ordinary reading remains untested. |
| [MS5 · Core interchange](milestones/ms05.md) | Can replacing the core change the operation behind fixed language components? | Closed. Reading/two-hop interchange qualified. The tool handoff passed on retired keys. Conversation stopped at the language interface. |
| [MS6 · Real-world language acquisition](milestones/ms06.md) | Can independently trained language components carry unfamiliar questions, prose and answers? | Acquisition and reader screening tested. Next question: can a frozen interface preserve evidence and support abstention on real passages without search? |
| [MS7 · Wikipedia retrieval](milestones/ms07.md) | Can a small core find the evidence it needs through Wikipedia? | Planned. Reuse frozen MS6 partners for search, grounded answers and verifiable citations. |

## What comes next

The open [MS6](milestones/ms06.md) question is whether a reader can preserve the relevant distinctions without being told in advance which spans matter. [MS5’s conversation screen](record/COG-EXP-019F0.md) showed why the distinction matters: two requests needing different answers can become identical before a core sees them. Supply evidence first; [MS7](milestones/ms07.md) adds the problem of finding it.

The [MS5 handoff](ms5.md#start-the-next-session-here) preserves the locked components, failed checks and spent panels. The transition does not authorize data acquisition, training, allocation or unsealing.

## The Closet Computer Test

Imagine a developer asking questions in Portuguese, working in Rust and Python, with one desktop in the closet. Could it handle the work as well as a contemporary hosted frontier model? This is a proposed future evaluation, **not** a benchmark result or a claim about the present prototype.

Before testing, specify hardware, held-out repositories, task sampling, tool access, latency requirements, acceptable quality gap and uncertainty analysis. Include debugging, feature work and tests. Compare a dated frontier baseline and a smaller non-modular system under equivalent conditions. Count the whole local system, including retrieval and tools. No remote model calls for the desktop candidate.

Publish outcomes per task and language with failures, latency, peak RAM and VRAM, active and installed parameters, training data and compute when known. Leave undisclosed quantities unknown. A win on a narrow reading task is a waypoint, not a coding result.
