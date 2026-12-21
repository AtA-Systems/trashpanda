# Join the research in 15 minutes

**Research brief · 21 December 2026.** [MS1–MS2](research/history.md) established the prototype and bilingual integration. [MS3](research/record/COG-J-033.md) tested independent scaling. We [accepted MS4 within a restricted domain](research/record/COG-MS-004-Results.md), not as proof of ordinary reading. [MS5](research/ms5.md) asks whether different cores can reuse the same language components. [Latest decision](research/record/COG-J-040.md).

## Minutes 0–3 · The bet

A programmer might want expert Rust and Python help in Portuguese without paying to run a model that also knows how to make soup. Could that developer use a desktop in a closet instead? We want to find out how much capability survives when we separate the parts that read and write a language from the part that solves a problem. [See how the components fit](research/architecture.md).

## Minutes 3–7 · One success and one trap

- [Bilingual integration](research/record/COG-EXP-013D.md): English and Spanish components could share a frozen core on familiar wording. Rearrange the wording and the result no longer held.
- [The wrong question](research/understand.md): when two roads went to the same place, a model could ignore an instruction and still be right. Our next tests had to distinguish following the instruction from guessing the destination.

## Minutes 7–12 · What changed our minds

Read [the swap decision](research/record/COG-J-032.md) and [its evidence](research/findings.md). A successful replacement demonstrates possibility, not reliability. In [18Z](research/record/COG-EXP-018Z.md), the wider reader recovered complete facts on 725 of 1,920 unfamiliar pairs. It gave correct answers in both languages on 1,128. Which metric would you want before replacing a reader? If a simpler monolith or translation pipeline meets the same goal more cheaply, that changes the engineering case for modularity.

## Minutes 12–15 · Choose a contribution

Read the [current research direction](research/roadmap.md) and [question register](research/record/Cognition-Questions.md). Bring an example where a shortcut would pass a proposed test to [Discussions](https://github.com/AtA-Systems/trashpanda/discussions). For implementation, choose [agreed work](https://github.com/AtA-Systems/trashpanda/issues) and confirm the base branch with the study owner. [How we work](research/contribute.md).

**First hour:** [verify the road result offline](research/reproduce.md). No GPU or checkpoint needed. Bring the output, the evidence revision and one interpretation you would challenge.
