# Research roadmap

**Question:** How little model can we run without giving up the capabilities a person actually uses? We test that through modular cognition. The stages below describe research questions, not a release schedule.

**Current stage · [MS5: interchangeable cores](ms5.md)** · 21 December 2026. The first design question is whether existing encoders and decoders can carry what a second core needs. A more general language encoder is a working hypothesis, not a decision to start pretraining.

| Stage | What counts | Evidence boundary |
| --- | --- | --- |
| MS1 · Prototype | Make the pieces work together and compare with a causal LM. | [Demonstrated](record/COG-MS-001-Results.md); [comparison](record/COG-MS-001-Comparison.md) did not isolate a general advantage. |
| MS2 · Bilingual integration | Fit English and Spanish interfaces to a shared core and demonstrate individual swaps. | [Demonstrated within scope](record/COG-MS-002-Results.md). Reliable first attempts remain open. |
| MS3 · Independent scaling | Vary one component at a time, control for refit variation, then test the assembled system. | [Demonstrated in 16A–D](record/COG-J-033.md). Bridge met the composition rule without joint retraining, not an independent reliability test. |
| MS4 · Bilingual reading | Assemble an interactive reader with separately trained components and switch answer language without rerunning the core. | [Accepted within a restricted domain](record/COG-MS-004-Results.md). This narrows the original goal. [Independent natural reading](record/COG-EXP-017E.md) remains unverified. |
| MS5 · Core interchange | Retain reading and independently install reasoning, tool-use (one known tool for external knowledge) and conversation cores, one at a time, behind fixed English and Spanish language components. | **[Encoder comparison reported](ms5.md)**. Test literal reuse separately from reuse after a shared interface redesign. No new core has qualified. |

## What comes next

1. Review the [paired encoder comparison](../../reports/cognition/ms5b2.md) after [MS5A](../../reports/cognition/ms5a.md) and [MS5B.1](../../reports/cognition/ms5b1.md). Separate loss of premises from failure to abstain on correct graphs before proposing training.
2. Decide whether to retain the existing language components or propose a new generation. The [language education alternatives](language-acquisition.md) are available for review now that the [MS4 decision](record/COG-J-040.md) is recorded. The [18Z results](record/COG-EXP-018Z.md) do not select a training source.
3. Establish reuse for each additional core separately. Automatic routing and multiple cores working together are not MS5 requirements. See the [handoff](ms5.md#start-the-next-session-here) before designing a study.

The [MS2 planning snapshot](record/Cognition-Roadmap.md) and [deferred questions](record/Cognition-Questions.md) record why earlier choices were made. For the original [MS3–MS5 design notes](../roadmap/modular-cognition.md) and [current findings](findings.md), distinguish proposals from results; see the [brief](../start-here.md) for the publication boundary.

## The Closet Computer Test

Imagine a developer asking questions in Portuguese, working in Rust and Python, with one desktop in the closet. Could it handle the work as well as a contemporary hosted frontier model? This is a proposed destination, **not** a benchmark result or a claim about the present prototype.

Before testing, specify hardware, held-out repositories, task sampling, tool access, latency requirements, acceptable quality gap and uncertainty analysis. Include debugging, feature work and tests. Compare a dated frontier baseline and a smaller non-modular system under equivalent conditions. Count the whole local system, including retrieval and tools. No remote model calls for the desktop candidate.

Publish outcomes per task and language with failures, latency, peak RAM and VRAM, active and installed parameters, training data and compute when known. Leave undisclosed quantities unknown. A win on a narrow reading task is a waypoint, not a coding result.
