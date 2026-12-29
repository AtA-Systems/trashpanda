# Experiment catalogue

The programme studies performant modular architecture; bilingual inputs are test cases.
All entries are provisional experiment records; none is a reviewed finding.

Milestones: [MS1](milestones/ms01.md) · [MS2](milestones/ms02.md) · [MS3](milestones/ms03.md) · [MS4](milestones/ms04.md) · [MS5](milestones/ms05.md) · [MS6](milestones/ms06.md) · [MS7](milestones/ms07.md) · [MS8](milestones/ms08.md) · [MS9](milestones/ms09.md) · [MS10](milestones/ms10.md)

[Publishing conventions](publishing.md) · [Reproduce](reproduce.md) · [Journal](journal.md) · [Limits](findings.md)

## [MS1](milestones/ms01.md)

| Study | Question | Status | Evidence |
| --- | --- | --- | --- |
| [COG-EXP-001](record/COG-EXP-001.md) | Interchangeable bits: replacing one component at a time | Reported | [interchangeable-bits](../../historical/reports/cognition/interchangeable-bits) |
| [COG-EXP-002](record/COG-EXP-002.md) | swapping architectures | Reported | [architecture](../../historical/reports/cognition/swaps/architecture) |
| [COG-EXP-003](record/COG-EXP-003.md) | replacing the middle module | Reported | [core](../../historical/reports/cognition/swaps/core) |
| [COG-EXP-004](record/COG-EXP-004.md) | composing familiar attributes into unfamiliar entities | Reported | [composition](../../historical/reports/cognition/swaps/composition) |
| [COG-EXP-005](record/COG-EXP-005.md) | learned dictionaries and explicit alignment | Reported | [learned](../../historical/reports/cognition/swaps/learned) |
| [COG-EXP-006](record/COG-EXP-006.md) | translating meanings never paired during alignment | Reported | [transfer](../../historical/reports/cognition/swaps/transfer) |
| [COG-EXP-007](record/COG-EXP-007.md) | Is multi-step processing isolated in the core? | Reported | [isolation](../../historical/reports/cognition/reasoning/isolation) |
| [COG-EXP-008](record/COG-EXP-008.md) | can one frozen core serve different inputs and outputs? | Reported | [modalities](../../historical/reports/cognition/reasoning/modalities) |
| [COG-EXP-009](record/COG-EXP-009.md) | upgrading only the reasoning core | Reported | [upgrade](../../historical/reports/cognition/reasoning/upgrade) |
| [COG-EXP-010](record/COG-EXP-010.md) | one core, four programs, two tools | Reported | [tools](../../historical/reports/cognition/reasoning/tools) |
| [COG-EXP-010B](record/COG-EXP-010B.md) | Can the core decide when to stop? | Reported | [autonomy](../../historical/reports/cognition/reasoning/autonomy) |
| [COG-EXP-010C](record/COG-EXP-010C.md) | Goal-directed tool selection | Reported | [planning](../../historical/reports/cognition/reasoning/planning) |
| [COG-EXP-010D](record/COG-EXP-010D.md) | Can predicted consequences prevent repeated actions? | Reported | [lookahead](../../historical/reports/cognition/reasoning/lookahead) |
| [COG-EXP-011](record/COG-EXP-011.md) | separate training versus end-to-end training | Reported | [monolith](../../historical/reports/cognition/reasoning/monolith) |

## [MS2](milestones/ms02.md)

| Study | Question | Status | Evidence |
| --- | --- | --- | --- |
| [COG-EXP-012](record/COG-EXP-012.md) | What changes when the same problem arrives as text? | Reported | [interface-fidelity](../../historical/reports/cognition/interface-fidelity) |
| [COG-EXP-012B](record/COG-EXP-012B.md) | What survives the interface, and does the core use it? | Reported | [slot-fidelity](../../historical/reports/cognition/slot-fidelity)<br>[cognition-slot-fidelity](../../historical/docs/experiments/cognition-slot-fidelity.md) |
| [COG-EXP-013A](record/COG-EXP-013A.md) | Does changing the training questions change how the core answers? | Reported | [query-training](../../historical/reports/cognition/query-training) |
| [COG-EXP-013B](record/COG-EXP-013B.md) | Separate query slots at fixed capacity | Reported | [query-roles](../../historical/reports/cognition/query-roles) |
| [COG-EXP-013B2](record/COG-EXP-013B2.md) | Can the original-width core serve as a structured control? | Inconclusive convergence | [query-roles-redo](../../historical/reports/cognition/query-roles-redo) |
| [COG-EXP-013C](record/COG-EXP-013C.md) | Core width versus training duration | Reported | [core-capacity](../../historical/reports/cognition/core-capacity) |
| [COG-EXP-013C2](record/COG-EXP-013C2.md) | Native input and output width | Reported | [interface-width](../../historical/reports/cognition/interface-width) |
| [COG-EXP-013D](record/COG-EXP-013D.md) | Can independently trained language interfaces preserve a frozen core’s capabilities? | Reported | [d13](../../historical/reports/cognition/d13) |
| [COG-EXP-014](record/COG-EXP-014.md) | What does independent language training cost at matched resources? | Mixed results | [ms2](../../historical/reports/cognition/ms2) |

## [MS3](milestones/ms03.md)

| Study | Question | Status | Evidence |
| --- | --- | --- | --- |
| [COG-EXP-013E](record/COG-EXP-013E.md) | Can a new language component replace an old one without retraining its partners? | Deferred | — |
| [COG-EXP-015](record/COG-EXP-015.md) | Can a new input interface inherit a frozen system’s skills? | Retrospective | [15](evidence/15.md) |
| [COG-EXP-016A](record/COG-EXP-016A.md) | Does a wider reasoning core improve bilingual answers at fixed exposure? | Reported | [16](evidence/16.md) |
| [COG-EXP-016B](record/COG-EXP-016B.md) | Can encoder width protect meaning when sentence structure changes? | Reported | [16](evidence/16.md) |
| [COG-EXP-016C](record/COG-EXP-016C.md) | How small can a decoder be for short bilingual answers? | Reported | [16](evidence/16.md) |
| [COG-EXP-016D](record/COG-EXP-016D.md) | Which independently trained components work together without adaptation? | Reported | [16](evidence/16.md) |

## [MS4](milestones/ms04.md)

| Study | Question | Status | Evidence |
| --- | --- | --- | --- |
| [COG-EXP-017A](record/COG-EXP-017A.md) | Does varied wording help Bridge answer rewritten questions about rewritten facts? | Reported | [17](evidence/17.md) |
| [COG-EXP-017B](record/COG-EXP-017B.md) | Can two independent decoders spell an unfamiliar name from the same answer slots? | Reported | [17](evidence/17.md) |
| [COG-EXP-017B2](record/COG-EXP-017B2.md) | Does training on longer names repair spelling transfer? | Reported | [17](evidence/17.md) |
| [COG-EXP-017D](record/COG-EXP-017D.md) | Can a bounded bilingual reader distinguish missing from conflicting evidence? | Reported | [17](evidence/17.md) |
| [COG-EXP-017E](record/COG-EXP-017E.md) | Can the bounded reader answer independently written passages? | Open | [17](evidence/17.md) |
| [COG-EXP-017V](record/COG-EXP-017V.md) | Can a larger reviewed vocabulary preserve familiar comprehension? | Proposed | [17](evidence/17.md) |
| [COG-EXP-017VC](record/COG-EXP-017VC.md) | Does doubling the object bank improve grounded reference resolution? | Reported | [17](evidence/17.md) |
| [COG-EXP-018A](record/COG-EXP-018A.md) | Can a bilingual reading test rule out answers based on word counts alone? | Reported | [18ab](evidence/18ab.md) |
| [COG-EXP-018B](record/COG-EXP-018B.md) | Does changing the representation of facts fix bilingual reading errors? | Reported | [18ab](evidence/18ab.md) |
| [COG-EXP-018B2](record/COG-EXP-018B2.md) | Would explicit mention binding help a reader extract unfamiliar facts? | Deferred | [18ab](evidence/18ab.md) |
| [COG-EXP-018X](record/COG-EXP-018X.md) | Does routing through predicted token links improve unfamiliar reading? | Reported | [18xy](evidence/18xy.md) |
| [COG-EXP-018Y](record/COG-EXP-018Y.md) | Do more distinct situations help at fixed wording and exposure? | Reported | [18xy](evidence/18xy.md) |
| [COG-EXP-018Z](record/COG-EXP-018Z.md) | Does a wider or deeper reader recover more facts from unfamiliar wording? | Reported | [18z](evidence/18z.md) |
| [COG-EXP-018ZB](record/COG-EXP-018ZB.md) | Can one T4 advance 18 independent readers faster without sharing gradients? | Reported | [18z](evidence/18z.md) |

## [MS5](milestones/ms05.md)

| Study | Question | Status | Evidence |
| --- | --- | --- | --- |
| [COG-EXP-019A](record/COG-EXP-019A.md) | Can the frozen 18B reader support a transitive comparison swap? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019B1](record/COG-EXP-019B1.md) | Can sentence splitting rescue the frozen encoders without losing familiar skills? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019B2](record/COG-EXP-019B2.md) | Does seeing directed chains during encoder training improve comparison extraction? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019B2A](record/COG-EXP-019B2A.md) | Does equivalent comparison wording change the number of extracted records? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019B2B](record/COG-EXP-019B2B.md) | Can more training on the same inputs resolve the comparison failures? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019C0](record/COG-EXP-019C0.md) | Can the frozen language components preserve and express contradictory evidence? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019C1](record/COG-EXP-019C1.md) | Can an independently trained direct reader qualify behind the frozen encoders? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019C2](record/COG-EXP-019C2.md) | Does learning-rate decay help a longer-trained reader? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019C3](record/COG-EXP-019C3.md) | Does rebalancing practice or exposing equality improve the reader? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019C4](record/COG-EXP-019C4.md) | Can the locked equality readers qualify across all four bilingual routes? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019D](record/COG-EXP-019D.md) | Can swapping only the core change a bilingual answer from direct reading to two-hop inference? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019E0](record/COG-EXP-019E0.md) | Can a frozen bilingual interface support a structured location lookup? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019E0B](record/COG-EXP-019E0B.md) | Can frozen encoders distinguish an item being mentioned from its location being supported? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019E1](record/COG-EXP-019E1.md) | Can a bounded lookup preserve both legacy endpoints and restore the reader exactly? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019E2L](record/COG-EXP-019E2L.md) | Can the frozen languages preserve the revised lookup contrasts? | Reported | [ms5](evidence/ms5.md) |
| [COG-EXP-019EB1](record/COG-EXP-019EB1.md) | Can the frozen bilingual endpoint use a learned lookup core without remapping objects? | Complete | [COG-EXP-019EB1-evidence](evidence/COG-EXP-019EB1-evidence.md) |
| [COG-EXP-019EQ1](record/COG-EXP-019EQ1.md) | Can a frozen lookup core qualify behind both languages on new evidence combinations? | Proposed | — |
| [COG-EXP-019EW3](record/COG-EXP-019EW3.md) | Can a core learn when to look up a fact and how to use the reply? | Complete | [COG-EXP-019EW3-evidence](evidence/COG-EXP-019EW3-evidence.md)<br>[ms5](evidence/ms5.md) |
| [COG-EXP-019F0](record/COG-EXP-019F0.md) | Can the frozen bilingual interface carry a conversation one fragment at a time? | Complete | [COG-EXP-019F0-evidence](evidence/COG-EXP-019F0-evidence.md) |

## [MS6](milestones/ms06.md)

| Study | Question | Status | Evidence |
| --- | --- | --- | --- |
| [COG-EXP-020S1](record/COG-EXP-020S1.md) | Can the restricted award interface preserve the required distinctions? | Deferred | — |
| [COG-EXP-020S2](record/COG-EXP-020S2.md) | How does independent language acquisition scale with natural text? | Open | [COG-EXP-020S2-evidence](evidence/COG-EXP-020S2-evidence.md)<br>[COG-EXP-020S2-evidence-amendment-02](evidence/COG-EXP-020S2-evidence-amendment-02.md)<br>[COG-EXP-020S2-evidence-amendment-03](evidence/COG-EXP-020S2-evidence-amendment-03.md)<br>[COG-EXP-020S2-evidence-amendment-04](evidence/COG-EXP-020S2-evidence-amendment-04.md)<br>[COG-EXP-020S2-evidence-amendment-05](evidence/COG-EXP-020S2-evidence-amendment-05.md)<br>[COG-EXP-020S2-evidence-amendment-06](evidence/COG-EXP-020S2-evidence-amendment-06.md) |
| [COG-EXP-020S2A](record/COG-EXP-020S2A.md) | Which message format preserves meaning at a fixed byte budget? | Proposed | — |
| [COG-EXP-020S2B](record/COG-EXP-020S2B.md) | Do anchors, variable length and pointers each earn their cost? | Proposed | — |
| [COG-EXP-020S2C](record/COG-EXP-020S2C.md) | Do the 10M readers and writers reach stable validation plateaus with adaptive rates? | Inconclusive convergence | [COG-EXP-020S2C-evidence-amendment-04](evidence/COG-EXP-020S2C-evidence-amendment-04.md)<br>[COG-EXP-020S2C-evidence](evidence/COG-EXP-020S2C-evidence.md)<br>[COG-EXP-020S2C-evidence-amendment-01](evidence/COG-EXP-020S2C-evidence-amendment-01.md)<br>[COG-EXP-020S2C-evidence-amendment-02](evidence/COG-EXP-020S2C-evidence-amendment-02.md)<br>[COG-EXP-020S2C-evidence-amendment-03](evidence/COG-EXP-020S2C-evidence-amendment-03.md) |
| [COG-EXP-020S2D](record/COG-EXP-020S2D.md) | Can existing extractive readers answer counterfactual questions and expose roles without a question? | Complete | [COG-EXP-020S2D-evidence](evidence/COG-EXP-020S2D-evidence.md) |
| [COG-EXP-020S2E](record/COG-EXP-020S2E.md) | Can a separate evaluator use a frozen passage without marked spans? | Complete | [COG-EXP-020S2E-evidence](evidence/COG-EXP-020S2E-evidence.md) |
| [COG-EXP-020S2F](record/COG-EXP-020S2F.md) | Does the receiver use question identity on seen and unseen examples? | Complete | [COG-EXP-020S2F-evidence](evidence/COG-EXP-020S2F-evidence.md) |
| [COG-EXP-020S2G](record/COG-EXP-020S2G.md) | Can a receiver identify the requested name from a frozen question? | Complete | [COG-EXP-020S2G-evidence](evidence/COG-EXP-020S2G-evidence.md) |
| [COG-EXP-020S2H](record/COG-EXP-020S2H.md) | Do independently encoded retrieval messages preserve who did what? | Complete | [COG-EXP-020S2H-evidence](evidence/COG-EXP-020S2H-evidence.md) |
| [COG-EXP-020S2I](record/COG-EXP-020S2I.md) | Can separately encoded phrases recover exact values and their evidence? | Complete | [COG-EXP-020S2I-evidence](evidence/COG-EXP-020S2I-evidence.md) |
| [COG-EXP-020S2J](record/COG-EXP-020S2J.md) | Can a separate verifier reject a value assigned to the wrong person? | Complete | [COG-EXP-020S2J-evidence](evidence/COG-EXP-020S2J-evidence.md) |
| [COG-EXP-020S2K](record/COG-EXP-020S2K.md) | Can one Trashpanda citation application use two independently pretrained readers? | Complete | [COG-EXP-020S2K-evidence](evidence/COG-EXP-020S2K-evidence.md) |
| [COG-EXP-020S3](record/COG-EXP-020S3.md) | Can independent writers copy unseen names and reformulate answers? | Proposed | — |
| [COG-EXP-020S4](record/COG-EXP-020S4.md) | Can a small core use frozen readers and writers across languages? | Proposed | — |
| [COG-EXP-020S4A](record/COG-EXP-020S4A.md) | Can a newly trained language partner replace the original without adaptation? | Proposed | — |
| [COG-EXP-020S5](record/COG-EXP-020S5.md) | Does grounded bilingual answering replicate on fresh prose, and what does reuse cost? | Proposed | — |

## [MS7](milestones/ms07.md)

| Study | Question | Status | Evidence |
| --- | --- | --- | --- |
| [COG-EXP-021](record/COG-EXP-021.md) | Can a small Wikipedia specialist find useful evidence for a frozen reader? | Complete | [COG-EXP-021-evidence](evidence/COG-EXP-021-evidence.md) |

## [MS8](milestones/ms08.md)

| Study | Question | Status | Evidence |
| --- | --- | --- | --- |
| [COG-EXP-022](record/COG-EXP-022.md) | Can pretrained reasoning blocks transfer between frozen language partners on a T4? | Complete | [COG-EXP-022-evidence](evidence/COG-EXP-022-evidence.md) |
| [COG-EXP-023](record/COG-EXP-023.md) | Can a block exchange beat both parents on direct choice without long generation? | Complete | [COG-EXP-023-evidence](evidence/COG-EXP-023-evidence.md) |
| [COG-EXP-024](record/COG-EXP-024.md) | Does the selected hybrid beat both intact models on new science questions? | Complete | [COG-EXP-024-evidence](evidence/COG-EXP-024-evidence.md) |
| [COG-EXP-025](record/COG-EXP-025.md) | Can an arithmetic adapter be trained and recovered behind frozen language blocks? | Complete | [COG-EXP-025-evidence](evidence/COG-EXP-025-evidence.md) |
| [COG-EXP-026](record/COG-EXP-026.md) | Does a learned arithmetic update transfer to a different shell? | Complete | [COG-EXP-026-evidence](evidence/COG-EXP-026-evidence.md) |
| [COG-EXP-027](record/COG-EXP-027.md) | Does the selected block exchange outperform a uniform merge on AIME 2024? | Deferred | [COG-EXP-027-evidence](evidence/COG-EXP-027-evidence.md) |
| [COG-EXP-028](record/COG-EXP-028.md) | Can a hybrid retain its direct-choice advantage at four bits? | Complete | [COG-EXP-028-evidence](evidence/COG-EXP-028-evidence.md) |
| [COG-EXP-029](record/COG-EXP-029.md) | Does the selected exchange help generate working Python functions? | Complete | [COG-EXP-029-evidence](evidence/COG-EXP-029-evidence.md) |
| [COG-EXP-030](record/COG-EXP-030.md) | Can the assistant maintain two interacting Python modules? | Complete | [COG-EXP-030-evidence](evidence/COG-EXP-030-evidence.md) |
| [COG-EXP-031](record/COG-EXP-031.md) | Does a larger coding model improve two-module maintenance? | Complete | [COG-EXP-031-evidence](evidence/COG-EXP-031-evidence.md) |
| [COG-EXP-032](record/COG-EXP-032.md) | Can a T4 retrain selected channels in the 14B coding specialist? | Complete | [COG-EXP-032-evidence](evidence/COG-EXP-032-evidence.md) |
| [COG-EXP-033](record/COG-EXP-033.md) | Does selective replacement help maintenance on new issues? | Deferred | [COG-EXP-033-evidence](evidence/COG-EXP-033-evidence.md) |
| [COG-EXP-034](record/COG-EXP-034.md) | Can one T4 serve a short request with a 30B coding model? | Deferred | [COG-EXP-034-evidence](evidence/COG-EXP-034-evidence.md) |
| [COG-EXP-035](record/COG-EXP-035.md) | Can explicit driver lookup restore the 30B placement test? | Deferred | [COG-EXP-035-evidence](evidence/COG-EXP-035-evidence.md) |
| [COG-EXP-036](record/COG-EXP-036.md) | Can regional delivery unblock the 30B placement pilot? | Deferred | [COG-EXP-036-evidence](evidence/COG-EXP-036-evidence.md) |
| [COG-EXP-037](record/COG-EXP-037.md) | Can the 30B coder generate from verified token IDs? | Complete | [COG-EXP-037-evidence](evidence/COG-EXP-037-evidence.md) |
| [COG-EXP-038](record/COG-EXP-038.md) | Can the 30B coder sustain three small programming requests? | Complete | [COG-EXP-038-evidence](evidence/COG-EXP-038-evidence.md) |
| [COG-EXP-039](record/COG-EXP-039.md) | How many HumanEval tasks does the 30B coder solve on a T4? | Deferred | [COG-EXP-039-evidence](evidence/COG-EXP-039-evidence.md) |
| [COG-EXP-040](record/COG-EXP-040.md) | Can the 30B coder solve more paired maintenance issues on its first answer? | Complete | [COG-EXP-040-evidence](evidence/COG-EXP-040-evidence.md) |
| [COG-EXP-041](record/COG-EXP-041.md) | Does the 30B coder solve issues on the second maintenance panel? | Complete | [COG-EXP-041-evidence](evidence/COG-EXP-041-evidence.md) |
| [COG-EXP-042](record/COG-EXP-042.md) | Does longer training improve held-out maintenance likelihood? | Complete | [COG-EXP-042-evidence](evidence/COG-EXP-042-evidence.md) |
| [COG-EXP-043](record/COG-EXP-043.md) | Do additional training passes improve executable fixes? | Complete | [COG-EXP-043-evidence](evidence/COG-EXP-043-evidence.md) |
| [COG-EXP-044](record/COG-EXP-044.md) | Does showing the public check improve a second attempt? | Deferred | [COG-EXP-044-evidence](evidence/COG-EXP-044-evidence.md) |
| [COG-EXP-045](record/COG-EXP-045.md) | Public feedback with isolated loader prompts | Complete | [COG-EXP-045-evidence](evidence/COG-EXP-045-evidence.md)<br>[COG-EXP-045-evidence-correction-01](evidence/COG-EXP-045-evidence-correction-01.md) |
| [COG-EXP-046](record/COG-EXP-046.md) | Independent two-module maintenance baseline | Complete | [COG-EXP-046-evidence](evidence/COG-EXP-046-evidence.md) |
| [COG-EXP-047](record/COG-EXP-047.md) | Diverse continuation from matched 14B checkpoints | Complete | [COG-EXP-047-evidence](evidence/COG-EXP-047-evidence.md) |
| [COG-EXP-048](record/COG-EXP-048.md) | Repeated copied-channel execution control | Complete | [COG-EXP-048-evidence](evidence/COG-EXP-048-evidence.md) |
| [COG-EXP-049](record/COG-EXP-049.md) | Diverse LoRA on independent engineering issues | Complete | [COG-EXP-049-evidence](evidence/COG-EXP-049-evidence.md) |
| [COG-EXP-050](record/COG-EXP-050.md) | Do new issues improve working repairs at a fixed training step? | Complete | [COG-EXP-050-evidence](evidence/COG-EXP-050-evidence.md) |
| [COG-EXP-051](record/COG-EXP-051.md) | Can a 0.5B coder provide a useful FP32 and NF4 baseline on one T4? | Complete | [COG-EXP-051-evidence](evidence/COG-EXP-051-evidence.md) |
| [COG-EXP-052](record/COG-EXP-052.md) | Does removing selected 0.5B channels spare code more than random removal? | Complete | [COG-EXP-052-evidence](evidence/COG-EXP-052-evidence.md) |
| [COG-EXP-053](record/COG-EXP-053.md) | Can we update only the selected original weights and resume exactly? | Complete | [COG-EXP-053-evidence](evidence/COG-EXP-053-evidence.md) |
| [COG-EXP-054](record/COG-EXP-054.md) | Can a global channel budget with protection thresholds spare coding? | Complete | [COG-EXP-054-evidence](evidence/COG-EXP-054-evidence.md) |
| [COG-EXP-055](record/COG-EXP-055.md) | One-pass FP32 specialization at a matched trainable count | Complete | [COG-EXP-055-evidence](evidence/COG-EXP-055-evidence.md) |
| [COG-EXP-056](record/COG-EXP-056.md) | Single full pass on the verified Python corpus | Complete | [COG-EXP-056-evidence](evidence/COG-EXP-056-evidence.md) |
| [COG-EXP-057](record/COG-EXP-057.md) | Coding after direct edits and a matched shuffle | Complete | [COG-EXP-057-evidence](evidence/COG-EXP-057-evidence.md) |
| [COG-EXP-058](record/COG-EXP-058.md) | Stock MBPP development baseline for cumulative removal | Complete | [COG-EXP-058-evidence](evidence/COG-EXP-058-evidence.md) |
| [COG-EXP-059](record/COG-EXP-059.md) | Cumulative scalar removal under exact generation constraints | Deferred | [COG-EXP-059-evidence](evidence/COG-EXP-059-evidence.md) |
| [COG-EXP-060](record/COG-EXP-060.md) | Cumulative scalar removal with corrected session lookup | Deferred | [COG-EXP-060-evidence](evidence/COG-EXP-060-evidence.md) |
| [COG-EXP-061](record/COG-EXP-061.md) | Independent qualification and held-out execution of a fixed mask | Complete | [COG-EXP-061-evidence](evidence/COG-EXP-061-evidence.md) |
| [COG-EXP-062](record/COG-EXP-062.md) | One coding pass on independently qualified scalar zeros | Complete | [COG-EXP-062-evidence](evidence/COG-EXP-062-evidence.md) |
| [COG-EXP-063](record/COG-EXP-063.md) | Local CPU repair diagnostic at update 18,432 | Complete | [COG-EXP-063-evidence](evidence/COG-EXP-063-evidence.md) |
| [COG-EXP-064](record/COG-EXP-064.md) | Final scalar weights on the original MBPP test panel | Complete | [COG-EXP-064-evidence](evidence/COG-EXP-064-evidence.md) |
| [COG-EXP-065](record/COG-EXP-065.md) | Scalar training on three earlier execution panels | Complete | [COG-EXP-065-evidence](evidence/COG-EXP-065-evidence.md) |
| [COG-EXP-066](record/COG-EXP-066.md) | Matched sparse controls: B, random coordinates from zero | Complete | [COG-EXP-066-evidence](evidence/COG-EXP-066-evidence.md) |
| [COG-EXP-067](record/COG-EXP-067.md) | B execution: random scalar locations from zero | Complete | [COG-EXP-067-evidence](evidence/COG-EXP-067-evidence.md) |
| [COG-EXP-068](record/COG-EXP-068.md) | C training: reclaimed coordinates from pretrained values | Deferred | [COG-EXP-068-evidence](evidence/COG-EXP-068-evidence.md) |
| [COG-EXP-069](record/COG-EXP-069.md) | C with verified pretrained initialization | Complete | [COG-EXP-069-evidence](evidence/COG-EXP-069-evidence.md) |
| [COG-EXP-070](record/COG-EXP-070.md) | C execution after training from stock | Complete | [COG-EXP-070-evidence](evidence/COG-EXP-070-evidence.md) |
| [COG-EXP-071](record/COG-EXP-071.md) | D on B’s random coordinates from stock | Complete | [COG-EXP-071-evidence](evidence/COG-EXP-071-evidence.md) |
| [COG-EXP-072](record/COG-EXP-072.md) | D execution at B’s random positions | Complete | [COG-EXP-072-evidence](evidence/COG-EXP-072-evidence.md) |

## [MS9](milestones/ms09.md)

| Study | Question | Status | Evidence |
| --- | --- | --- | --- |

## [MS10](milestones/ms10.md)

| Study | Question | Status | Evidence |
| --- | --- | --- | --- |
