# Research roadmap

**Question:** How little model can we run without giving up the capabilities a person actually uses? We test that through modular cognition. The stages below describe research questions, not a release schedule.

| Stage | What counts | Evidence boundary |
| --- | --- | --- |
| MS1 · Prototype | Make the pieces work together and compare with a causal LM. | [Demonstrated](record/COG-MS-001-Results.md); [comparison](record/COG-MS-001-Comparison.md) did not isolate a general advantage. |
| MS2 · Bilingual integration | Fit English and Spanish interfaces to a shared core and demonstrate individual swaps. | [Demonstrated within scope](record/COG-MS-002-Results.md). Reliable first attempts remain open. |
| MS3 · Independent scaling | Vary one component at a time, control for refit variation, then test the assembled system. | [Demonstrated in 16A–D](record/COG-J-033.md). Bridge met the composition rule without joint retraining, not an independent reliability test. |
| MS4 · Reading | Give the same passage and question to a reader, choose the answer language independently and test unsupported questions. | **Open.** [17](record/COG-J-034.md) and [18](record/COG-J-037.md) expose a wording gap. Require changed evidence, independent writers and all four directions. [Broader language acquisition](language-acquisition.md) is deferred until after MS4. |
| MS5 · Core interchange | Hold the language components fixed and try different reasoning cores. | A common interface doesn't guarantee common semantics. Test each pairing before considering routing. |

The [MS2 planning snapshot](record/Cognition-Roadmap.md) and [deferred questions](record/Cognition-Questions.md) record why earlier choices were made. For the original [MS3–MS5 design notes](../roadmap/modular-cognition.md) and [current findings](findings.md), distinguish proposals from results; see the [brief](../start-here.md) for the publication boundary.

## The Closet Computer Test

Imagine a developer asking questions in Portuguese, working in Rust and Python, with one desktop in the closet. Could it handle the work as well as a contemporary hosted frontier model? This is a proposed destination, **not** a benchmark result or a claim about the present prototype.

Before testing, specify hardware, held-out repositories, task sampling, tool access, latency requirements, acceptable quality gap and uncertainty analysis. Include debugging, feature work and tests. Compare a dated frontier baseline and a smaller non-modular system under equivalent conditions. Count the whole local system, including retrieval and tools. No remote model calls for the desktop candidate.

Publish outcomes per task and language with failures, latency, peak RAM and VRAM, active and installed parameters, training data and compute when known. Leave undisclosed quantities unknown. A win on a narrow reading task is a waypoint, not a coding result.
