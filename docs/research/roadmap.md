# Research roadmap

Can a modular architecture preserve useful quality while lowering or controlling cost? The programme studies components that can be trained, swapped and run independently under bounded resources. English and Spanish are a controlled interface test for that architectural question, not the model objective.

These are provisional experiment records; no reviewed or published findings are reported here.

**Current stage · [MS5 · core interchange](milestones/ms05.md)** · 21 December 2026. The detailed [MS5 design](ms5.md) asks whether a fixed language interface can carry a task to a second core and what changes when only the core is replaced. The selected language encoders passed the MS5B.2B extraction and retention gates, but the installed reader still fails indirect abstention; a more general encoder remains a hypothesis.

## Milestones

| Stage | Research question | Current boundary |
| --- | --- | --- |
| [MS1 · Prototype](milestones/ms01.md) | Can independently trained modules compose through an interface, and how does that compare with a causal baseline? | Components exchanged on controlled tasks; no general quality or cost advantage was established. |
| [MS2 · Shared-core integration](milestones/ms02.md) | Can independently trained English and Spanish interface components share one core and be swapped individually? | Familiar templates worked; changed wording and first-attempt reliability remain open. |
| [MS3 · Independent scaling](milestones/ms03.md) | Can components be scaled and assembled without joint retraining? | Bridge assembled within its selected task scope; this is composition evidence, not a reliability guarantee. |
| [MS4 · Bounded reading](milestones/ms04.md) | Can separately trained language components support a bounded reading interface and switch answer language? | A restricted synthetic reading reference passed; ordinary reading remains untested. |
| [MS5 · Core interchange](milestones/ms05.md) | Can replacing only the core change the operation behind fixed language components? | The encoders met their extraction targets. The reader still answers some questions it should decline. Core interchange remains untested. |

## What comes next

The current handoff is [MS5’s detailed start point](ms5.md#start-the-next-session-here). It preserves spent panels and locked components and records the conditions for the next proposal. A design, reproduction guide or evidence page describes a procedure; it does not authorize training, allocation or unsealing.

## The Closet Computer Test

Imagine a developer asking questions in Portuguese, working in Rust and Python, with one desktop in the closet. Could it handle the work as well as a contemporary hosted frontier model? This is a proposed future evaluation, **not** a benchmark result or a claim about the present prototype.

Before testing, specify hardware, held-out repositories, task sampling, tool access, latency requirements, acceptable quality gap and uncertainty analysis. Include debugging, feature work and tests. Compare a dated frontier baseline and a smaller non-modular system under equivalent conditions. Count the whole local system, including retrieval and tools. No remote model calls for the desktop candidate.

Publish outcomes per task and language with failures, latency, peak RAM and VRAM, active and installed parameters, training data and compute when known. Leave undisclosed quantities unknown. A win on a narrow reading task is a waypoint, not a coding result.
