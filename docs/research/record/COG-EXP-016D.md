# Which independently trained components work together without adaptation?

**COG-EXP-016D · MS3 · Reported**

[Evidence and reproduction](../evidence/16.md) · [Decision](COG-J-033.md) · [Findings](../findings.md)

We assembled seven configurations within each parent, without fitting or seed selection. The rule required canonical accuracy within five percentage points of installed or better, then prioritized the weakest parent's familiar prose result before cost and alternate wording.

**Only bridge qualified among the six replacements.** Its [128-wide encoders](COG-EXP-016B.md), [installed core](COG-EXP-016A.md) and [64-wide decoders](COG-EXP-016C.md) scored 5,734 canonical pairs against 5,861 installed, 5,607 familiar pairs and just 855 alternate pairs, each out of 6,144. The worst familiar parent scored 1,782/2,048. Compact used the same parameter count but a fresh core and missed the canonical floor (5,363). This contrast changes training history, not core width.

**Decision:** Accept bridge (2,524,362 deployed bilingual parameters) as the historical MS4 baseline. The panel selected it; it did not independently certify it. Some training facts recur and alternate constructions were already examined in 16B. Require a new locked comparison before claiming reliable transfer.
