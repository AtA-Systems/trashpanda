# Journal 023 · Give the monolith intermediate supervision too

[COG-J-023 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

2026-12-15 UTC · Design revision, not a result · COG-MS-002 · COG-RQ-013, 003 · [Follows 022](COG-J-022.md) · [14 v2 and handoff](COG-EXP-014.md) · [Discussion #99](https://github.com/AtA-Systems/trashpanda/discussions/99)

**Problem.** [Design v1](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-014/ce3903d0385048ee2edd55d485249600cda3aed0) compared a separately trained system that saw structured supervision to a monolith that saw only answers. J0 supplied an answer-only modular comparison but there was no supervised monolith. The earlier modular studies also supplied more recipe-development experience. Matching stored weights does not remove either asymmetry.

**Revision.** Retain J0 and add M+ with training-only auxiliary heads reading the prompt, not the teacher-forced answer. Compare M+ against M to measure the value of this particular supervision package. Compare J to S from the same newly trained structured checkpoint. Charge all stages. Equal validation-only tuning allowances reduce, but cannot erase, historical tuning bias. Neither a supervision advantage nor an architecture advantage is assumed.

**What could change the decision?** A close terminal score can hide a large learning-cost difference or regressions on edited facts. Track validation learning curves, pair success and all-four success. Plan at least five confirmatory blocks, subject to a precision analysis. Distinguish non-inferiority, inferiority and unresolved evidence, with matched compute primary and exposure secondary. If uncertainty exceeds what the study can resolve, say so.

**Replacement scope.** Keep the single-component check agreed in [021](COG-J-021.md), but apply it to new S systems at the predeclared compute endpoint. This supersedes v1’s legacy 13D refits. Report incremental cost separately. Repeated refits and double swaps stay in [13E](COG-EXP-013E.md), M3.

**Next:** plan 14A profiling, tuning and precision checks before freezing 14B–D. No pilot, training, test scoring or allocation authorized by publication.
