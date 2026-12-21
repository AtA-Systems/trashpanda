# Modular cognition

[Historical context](../history.md) · [Current brief](../../start-here.md)

**Original question.** Can we separate the language a system understands and speaks from the capability that solves a task? The [original architecture](COG-J-001.md) included external memory and adaptive depth. The [current investigation](COG-J-008.md) focuses on replaceability and capability transfer without requiring persistent memory.

```text
Text → language encoder → latent input slots → shared recurrent core
     → latent answer slots → language decoder → text
```

Tokenization belongs inside the language components. Slots are numeric tensors with masks. Interchangeability requires shared meaning, not just matching shapes. Replacing a component means keeping its partners fixed and measuring what changes. See the [wire specification](https://github.com/AtA-Systems/trashpanda/blob/32d2e84a354509e7e927a7038fe764b5eb3d11b0/docs/implementation/cognition.md). This is distinct from the monolithic Qwen3 recipe called `cognitive-core`.

**Working hypothesis.** We can train components against agreed interfaces, swap or scale them separately, and characterize the capability that survives. Quality, data requirements, operating cost and extensibility carry different weight in different deployments. No single score settles the question.

- [Milestone 1](https://github.com/AtA-Systems/trashpanda/milestone/1) **complete**: bilingual prototype and comparative evidence, not a declaration of superiority. [Integration PR #79](https://github.com/AtA-Systems/trashpanda/pull/79) merged into `main` after the research milestone closed.
- [Milestone 2](https://github.com/AtA-Systems/trashpanda/milestone/2) **complete**: integrated language proof of concept. [MS2 results](COG-MS-002-Results.md) · [Journal 032](COG-J-032.md). Successful swaps do not guarantee every refit will work. [Experiment 12](COG-EXP-012.md) is complete. [Experiment 12B](COG-EXP-012B.md) is complete. [13A](COG-EXP-013A.md) tested data; [13B](COG-EXP-013B.md) tested query roles. [13C](COG-EXP-013C.md) compared capacity. [13C2](COG-EXP-013C2.md) tested interface width. [13B2](COG-EXP-013B2.md) established a structured control at the terminal budget. [Journal 016](COG-J-016.md) explains the return to [13D language integration](COG-EXP-013D.md). It passed on familiar wording only; [Journal 019](COG-J-019.md) proposed testing replacement. [Experiment 14](COG-EXP-014.md) now includes single swaps. Full [13E](COG-EXP-013E.md) moves to M3 ([Journal 021](COG-J-021.md)).

[Roadmap](Cognition-Roadmap.md) · [Journal](../journal.md) · [Questions](Cognition-Questions.md) · [Experiments](../experiments.md) · [Epic #69](https://github.com/AtA-Systems/trashpanda/issues/69)
