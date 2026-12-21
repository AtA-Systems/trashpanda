# Does a wider reasoning core improve bilingual answers at fixed exposure?

**COG-EXP-016A · MS3 · Reported**

[Evidence and reproduction](../evidence/16.md) · [Decision](COG-J-033.md) · [Findings](../findings.md)

We kept the [13D](COG-EXP-013D.md) language modules and slot interface fixed. Three parents each received five new cores. A new 256-wide core controls for refitting; the installed one controls for what a replacement would displace.

**At 3,000 updates, 512 barely changed the pooled result.** It answered both questions correctly in 5,491 of 6,144 language-route pairs versus 5,472 for fresh 256. It gained 562 pairs and lost 543; two of three parents got worse. The installed core reached 5,848. Width 1024 fell to 211, also failing on structured inputs (100/3,072).

We lost 1,100 updates per fit before the first training save and restarted from seed. After validation review we closed all fits before test, short of the planned 10,000. Of the four available work-matched snapshots, 128 led with 4,152/6,144. Width 64 never reached the reference budget. These are short-run trade-offs, not convergence or latency estimates.

**Decision:** Keep the installed core in the [composition comparison](COG-EXP-016D.md) alongside fresh alternatives. Revisit size with a separately budgeted stability and duration control, not a continuation chosen on these scores.
