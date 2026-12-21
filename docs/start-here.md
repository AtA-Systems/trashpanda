# Join the research in 15 minutes

**Research brief · 21 December 2026.** The published evidence here goes through [MS2 closeout](research/record/COG-MS-002-Results.md), journal 032 ([source revisions](research/history.md)). Newer work on independent component scaling and bilingual reading is in progress. This brief does not report results from active runs.

## Minutes 0–3 · The bet

A programmer might want expert Rust and Python help in Portuguese without paying to run a model that also knows how to make soup. Could that developer use a desktop in a closet instead? We want to find out how much capability survives when we separate the parts that read and write a language from the part that solves a problem. [See how the components fit](research/architecture.md).

## Minutes 3–7 · One success and one trap

- [Bilingual integration](research/record/COG-EXP-013D.md): English and Spanish components could share a frozen core on familiar wording. Rearrange the wording and the result no longer held.
- [The wrong question](research/understand.md): when two roads went to the same place, a model could ignore an instruction and still be right. Our next tests had to distinguish following the instruction from guessing the destination.

## Minutes 7–12 · What changed our minds

Read [the swap decision](research/record/COG-J-032.md) and [its evidence](research/findings.md). A successful replacement demonstrates possibility, not reliability. A convincing next result would count failed refits, test unfamiliar wording and keep the other components fixed. If a simpler monolith or translation pipeline meets the same goal more cheaply, that changes the engineering case for modularity.

## Minutes 12–15 · Choose a contribution

Read the [current research direction](research/roadmap.md) and [question register](research/record/Cognition-Questions.md). Bring an example where a shortcut would pass a proposed test to [Discussions](https://github.com/AtA-Systems/trashpanda/discussions). For implementation, choose [agreed work](https://github.com/AtA-Systems/trashpanda/issues) and confirm the base branch with the study owner. [How we work](research/contribute.md).

**First hour:** [verify the road result offline](research/reproduce.md). No GPU or checkpoint needed. Bring the output, the evidence revision and one interpretation you would challenge.
