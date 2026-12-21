# Does training on longer names repair spelling transfer?

**COG-EXP-017B2 · MS4 · Reported**

Replacing every fourth short literal with a long one raised joint exact on novel 13–16-character strings from 0 to 29/1,152 across three starts. Joint short hits fell from 856 to 841 of 1,152. Removing spelling again eliminated exact name recovery.

Both arms used [17B](COG-EXP-017B.md) oracle slots and fresh weights. Fewer premature endings did not yield reliable copying. Exposure to input positions and target lengths changed together; the wide arm did not extrapolate beyond its training range.

[Evidence and reproduction](../evidence/17.md) · [Aggregate report](../../../reports/cognition/17.md#17b-and-17b2-literal-transport) · [Journal 034](COG-J-034.md) · [Findings](../findings.md)
