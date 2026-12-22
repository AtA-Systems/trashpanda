# Experiment catalogue

Start with [the two roads](understand.md) or [check the results offline](reproduce.md). Search by stable ID or topic. Reported means results exist, not that a test passed.

[MS1 prototype](record/COG-MS-001-Results.md) · [MS2 integration](record/COG-MS-002-Results.md) · [14A–H evidence](../../historical/reports/cognition/ms2/README.md) · [Journal](journal.md)

## MS1

| Study | Question | Status |
| --- | --- | --- |
| [COG-EXP-001](record/COG-EXP-001.md) | Interchangeable bits: replacing one component at a time | Reported |
| [COG-EXP-002](record/COG-EXP-002.md) | swapping architectures | Reported |
| [COG-EXP-003](record/COG-EXP-003.md) | replacing the middle module | Reported |
| [COG-EXP-004](record/COG-EXP-004.md) | composing familiar attributes into unfamiliar entities | Reported |
| [COG-EXP-005](record/COG-EXP-005.md) | learned dictionaries and explicit alignment | Reported |
| [COG-EXP-006](record/COG-EXP-006.md) | translating meanings never paired during alignment | Reported |
| [COG-EXP-007](record/COG-EXP-007.md) | Is multi-step processing isolated in the core? | Reported |
| [COG-EXP-008](record/COG-EXP-008.md) | can one frozen core serve different inputs and outputs? | Reported |
| [COG-EXP-009](record/COG-EXP-009.md) | upgrading only the reasoning core | Reported |
| [COG-EXP-010](record/COG-EXP-010.md) | one core, four programs, two tools | Reported |
| [COG-EXP-010B](record/COG-EXP-010B.md) | Can the core decide when to stop? | Reported |
| [COG-EXP-010C](record/COG-EXP-010C.md) | Goal-directed tool selection | Reported |
| [COG-EXP-010D](record/COG-EXP-010D.md) | Can predicted consequences prevent repeated actions? | Reported |
| [COG-EXP-011](record/COG-EXP-011.md) | separate training versus end-to-end training | Reported |

## MS2

| Study | Question | Status |
| --- | --- | --- |
| [COG-EXP-012](record/COG-EXP-012.md) | What changes when the same problem arrives as text? | Reported |
| [COG-EXP-012B](record/COG-EXP-012B.md) | What survives the interface, and does the core use it? | Reported |
| [COG-EXP-013A](record/COG-EXP-013A.md) | Does changing the training questions change how the core answers? | Reported |
| [COG-EXP-013B](record/COG-EXP-013B.md) | Separate query slots at fixed capacity | Reported |
| [COG-EXP-013B2](record/COG-EXP-013B2.md) | Can the original-width core serve as a structured control? | Inconclusive convergence |
| [COG-EXP-013C](record/COG-EXP-013C.md) | Core width versus training duration | Reported |
| [COG-EXP-013C2](record/COG-EXP-013C2.md) | Native input and output width | Reported |
| [COG-EXP-013D](record/COG-EXP-013D.md) | Can independently trained language interfaces preserve a frozen core’s capabilities? | Reported |
| [COG-EXP-014](record/COG-EXP-014.md) | What does independent language training cost at matched resources? | Mixed results |

## MS3

| Study | Question | Status |
| --- | --- | --- |
| [COG-EXP-013E](record/COG-EXP-013E.md) | Can a new language component replace an old one without retraining its partners? | Deferred |
| [COG-EXP-015](record/COG-EXP-015.md) | Can a new input interface inherit a frozen system’s skills? | Retrospective |
| [COG-EXP-016A](record/COG-EXP-016A.md) | Does a wider reasoning core improve bilingual answers at fixed exposure? | Reported |
| [COG-EXP-016B](record/COG-EXP-016B.md) | Can encoder width protect meaning when sentence structure changes? | Reported |
| [COG-EXP-016C](record/COG-EXP-016C.md) | How small can a decoder be for short bilingual answers? | Reported |
| [COG-EXP-016D](record/COG-EXP-016D.md) | Which independently trained components work together without adaptation? | Reported |

## MS4

| Study | Question | Status |
| --- | --- | --- |
| [COG-EXP-017A](record/COG-EXP-017A.md) | Does varied wording help Bridge answer rewritten questions about rewritten facts? | Reported |
| [COG-EXP-017B](record/COG-EXP-017B.md) | Can two independent decoders spell an unfamiliar name from the same answer slots? | Reported |
| [COG-EXP-017B2](record/COG-EXP-017B2.md) | Does training on longer names repair spelling transfer? | Reported |
| [COG-EXP-017D](record/COG-EXP-017D.md) | Can a bounded bilingual reader distinguish missing from conflicting evidence? | Reported |
| [COG-EXP-017E](record/COG-EXP-017E.md) | Can the bounded reader answer independently written passages? | Open |
| [COG-EXP-017V](record/COG-EXP-017V.md) | Can a larger reviewed vocabulary preserve familiar comprehension? | Proposed |
| [COG-EXP-017VC](record/COG-EXP-017VC.md) | Does doubling the object bank improve grounded reference resolution? | Reported |
| [COG-EXP-018A](record/COG-EXP-018A.md) | Can a bilingual reading test rule out answers based on word counts alone? | Reported |
| [COG-EXP-018B](record/COG-EXP-018B.md) | Does changing the representation of facts fix bilingual reading errors? | Reported |
| [COG-EXP-018B2](record/COG-EXP-018B2.md) | Would explicit mention binding help a reader extract unfamiliar facts? | Deferred |
| [COG-EXP-018X](record/COG-EXP-018X.md) | Does routing through predicted token links improve unfamiliar reading? | Reported |
| [COG-EXP-018Y](record/COG-EXP-018Y.md) | Do more distinct situations help at fixed wording and exposure? | Reported |
| [COG-EXP-018Z](record/COG-EXP-018Z.md) | Does a wider or deeper reader recover more facts from unfamiliar wording? | Reported |
| [COG-EXP-018ZB](record/COG-EXP-018ZB.md) | Can one T4 advance 18 independent readers faster without sharing gradients? | Reported |

## MS5

| Study | Question | Status |
| --- | --- | --- |
| [COG-EXP-019A](record/COG-EXP-019A.md) | Can the frozen 18B reader support a transitive comparison swap? | Reported |
| [COG-EXP-019B1](record/COG-EXP-019B1.md) | Can sentence splitting rescue the frozen encoders without losing familiar skills? | Reported |
| [COG-EXP-019B2](record/COG-EXP-019B2.md) | Does seeing directed chains during encoder training improve comparison extraction? | Reported |
| [COG-EXP-019B2A](record/COG-EXP-019B2A.md) | Does equivalent comparison wording change the number of extracted records? | Reported |
| [COG-EXP-019B2B](record/COG-EXP-019B2B.md) | Can more training on the same inputs resolve the comparison failures? | Reported |
| [COG-EXP-019C0](record/COG-EXP-019C0.md) | Can the frozen language components preserve and express contradictory evidence? | Reported |
| [COG-EXP-019C1](record/COG-EXP-019C1.md) | Can an independently trained direct reader qualify behind the frozen encoders? | Reported |
| [COG-EXP-019C2](record/COG-EXP-019C2.md) | Does learning-rate decay help a longer-trained reader? | Reported |
| [COG-EXP-019C3](record/COG-EXP-019C3.md) | Does rebalancing practice or exposing equality improve the reader? | Reported |
| [COG-EXP-019C4](record/COG-EXP-019C4.md) | Can the locked equality readers qualify across all four bilingual routes? | Reported |
| [COG-EXP-019D](record/COG-EXP-019D.md) | Can swapping only the core change a bilingual answer from direct reading to two-hop inference? | Reported |
| [COG-EXP-019E0](record/COG-EXP-019E0.md) | Can a frozen bilingual interface support a structured location lookup? | Reported |
| [COG-EXP-019E0B](record/COG-EXP-019E0B.md) | Can frozen encoders distinguish an item being mentioned from its location being supported? | Reported |
| [COG-EXP-019E1](record/COG-EXP-019E1.md) | Can a bounded lookup preserve both legacy endpoints and restore the reader exactly? | Reported |
