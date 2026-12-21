# 006 — From following instructions to pursuing a goal

[COG-J-006 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

Recorded: 2026-12-14 UTC · Retrospective reconstruction · Experiments 10, 10B and 10C

**Can the core use a real result?** In one [experiment 10](COG-EXP-010.md) case, the core looked up 2 in a private table, got 7, then added 8 modulo 10 to return 5. Across 12,288 cases, every second call used the first live return correctly. The direct model couldn't see the private table, so the comparison partly measured information access. And the program prescribed two calls.

**Can it stop on its own?** In [10B](COG-EXP-010B.md), the core received no requested length. It matched every expert trace, including cases needing five to eight calls after training on zero to four. But the current digit selected a local instruction that indicated an operation or signaled a stop. The core learned to follow those cues.

**What if we supply only a destination instead of instructions?** [10C](COG-EXP-010C.md) let the core choose coordinate changes, swaps and when to finish. On longer starting problems, reward alone achieved 98.58% success without expert actions, imitation 99.17% and imitation followed by reward 99.70%. The hybrid didn't win every seed. The inputs still indicated how each coordinate compared with the goal; a reactive strategy could work.

Looking back at every clean failure revealed the same pattern: the core swapped equal coordinates or swapped back and forth until time ran out. Could it anticipate the loop before acting?

[Previous](COG-J-005.md) · [Journal](../journal.md) · [Next: predicting consequences](COG-J-007.md)
