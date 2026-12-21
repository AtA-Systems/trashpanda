# 004 — Same meanings, different dictionaries

[COG-J-004 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

Recorded: 2026-12-14 UTC · Retrospective reconstruction · Experiments 5–6

Two classifiers can identify the same eight values but encode them with different vectors. What happens if we use those vectors as dictionaries for other components?

In [5 · Learned dictionaries](COG-EXP-005.md), partners trained separately against the same learned dictionary scored **99.37–99.87%**. Crossing two incompatible dictionaries gave 46.72% in one direction and 50.90% in the other. A translation fitted to all eight values restored both to about 99.6%. That repair could have been little more than a complete phrasebook.

[6 · Partial translation](COG-EXP-006.md) asked what happened when the phrasebook was incomplete. Both networks already knew all 64 two-attribute meanings. Only some correspondences between their internal representations were supplied. On the same 32 unpaired meanings, exact accuracy rose from **1.01%** without translation to **51.25%** with 16 pairs and **92.44%** with 32.

The examples mattered. Eight pairs covered every attribute value, but each value appeared with only one partner. That made it hard to tell which attribute contributed what. The networks also shared factor labels and architecture. This was transfer of a translation, not acquisition of a new concept.

We could keep studying how few pairs would suffice. But a good translator could connect two components that do very little reasoning. What work was the core actually doing?

[Previous](COG-J-003.md) · [Journal](../journal.md) · [Next: isolating reasoning](COG-J-005.md)
