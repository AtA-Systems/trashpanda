# Journal 033 · Keep the installed core when shrinking the bilingual system

[COG-J-033 · Journal](../journal.md) · 2026-12-20 UTC · [Findings](../findings.md) · [Evidence](../evidence/16.md)

## Prior question

[Journal 032](COG-J-032.md) left reliability across partners open. For [COG-RQ-008](Cognition-Questions.md), does changing the size of one module buy useful performance, and do independently trained replacements still work together?

## Evidence

- [16A](COG-EXP-016A.md): closing early left no consistent advantage for a wider core. Installed beat every refit in the pooled language result.
- [16B](COG-EXP-016B.md): 128 retained much familiar reading but even the best alternate score was only 1,086/6,144.
- [16C](COG-EXP-016C.md): 64 reconstructed every clean combination at close. On integrated default answers it trailed fresh 256 by 17 pairs.
- [16D](COG-EXP-016D.md): bridge alone cleared the canonical floor among replacements. Familiar accuracy ranged from 1,782 to 1,919 out of 2,048 by parent. Alternate accuracy was only 855/6,144 overall.

## Decision and alternatives

Accept **bridge** as the historical starting point for MS4, not an independently certified reader. Two 128-wide encoders, the installed MS2 core and two 64-wide decoders cost 2,524,362 parameters. Keep installed as the canonical control; it lacks a comparable prose condition. Compact cost as much and failed the floor. Light was cheaper but lost more. The larger language variant led on alternate wording, a diagnostic that cannot override the gate.

Reopen the core choice after a prospective comparison controlling exposure and stability. Reopen language size if broader training constructions or richer answers change the cost trade-off. Use new locked material and report the weakest parent before claiming reliability. Neither partner compatibility nor success on short familiar sentences settles general reading.
