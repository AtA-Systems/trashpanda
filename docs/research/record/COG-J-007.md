# 007 — Can the core see a loop coming?

[COG-J-007 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

Recorded: 2026-12-14 UTC · Retrospective reconstruction · Experiment 10D

At `(20,20)`, swapping the coordinates does nothing. Predicting one move can catch that. But after moving to `(20,21)`, a swap looks productive until the next swap takes you straight back. That distinction mattered in a [recorded 10D case](COG-EXP-010D.md): one-step lookahead timed out; two steps reached `(17,22)` in five calls.

We kept the 10C policies frozen. A separate network learned to predict tool returns. **We supplied the decision rule:** reject a move predicted to leave the state unchanged or, in two-step mode, to lead the policy back to the starting state on its next move.

Across the three policies, one-step prediction left 129 failures. Two-step prediction rescued **145 of the original 154 failures** but introduced **three** by blocking useful moves. Twelve failures remained. Exact two-step outcomes eliminated all clean failures. A simpler rule that avoided retrying a state–action pair left 28 and introduced none.

The same cases that suggested the fix were reused. These are regression results, not fresh validation, and the counts are policy–case pairs. Two-step prediction also required five extra hypothetical policy evaluations per decision. Fewer real calls didn't establish lower total cost.

A natural follow-up, **10E**, would ask whether the system could learn when and how far to look ahead. Before pursuing it, we needed to ask whether this was the main obstacle to a working language system.

[Previous](COG-J-006.md) · [Journal](../journal.md) · [Next: the integrated proof of concept](COG-J-008.md)
