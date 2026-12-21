# Can encoder width protect meaning when sentence structure changes?

**COG-EXP-016B · MS3 · Reported**

[Evidence and reproduction](../evidence/16.md) · [Decision](COG-J-033.md) · [Findings](../findings.md)

We trained 24 encoders against frozen structured targets, not answer scores. Within each parent, both output languages read the same core answer. The same worlds appeared in controlled wording (C), familiar prose (N) and withheld constructions using known words (P).

**No width preserved familiar performance.** After 5,000 updates, width 128 scored 5,796 C, 5,626 N and 835 P out of 6,144 each. Fresh 256 led on P with 1,086, down from 5,649 N. Even where structured input succeeded it managed only 1,078/5,914 P. Width 512 led on N but not P. Width 64's smaller drop started from only 2,085 N; one parent supplied 1,496 of those successes.

**Decision:** Compare 128 for cost and 256 as reference in [16D](COG-EXP-016D.md). Neither demonstrates flexible reading. Test broader construction coverage on new material before attributing the deficit to size alone.
