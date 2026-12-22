# Limits and negative results

The short version: components can compose on selected synthetic tasks, but these records do not establish a general quality or cost advantage. Changed wording can collapse performance, an aggregate pass can hide a component failure, and the MS5 core swap is limited to a small controlled task. Start with the [roadmap](roadmap.md), [MS5 milestone](milestones/ms05.md), and [reproduction guide](reproduce.md) for the progression, current boundary, and checks available to readers.

The evidence links below point to primary records and frozen or reproducible evidence. A controlled result does not widen the task beyond its protocol.

| Question | Recorded observation | Limit that remains |
| --- | --- | --- |
| Can components learn separately? | [COG-EXP-001](record/COG-EXP-001.md) exchanged 25 encoder/decoder combinations on noisy bit pairs, with accuracy from 95.21% to 99.98%. | Compatibility on a tiny symbolic task did not mean equal accuracy or broad interoperability. |
| Is the language encoder the only bottleneck? | [COG-EXP-012B](record/COG-EXP-012B.md) found 20/576 structured fork pairs both correct even with the encoder bypassed. | The graph types were unfamiliar and the original test was misleading; see [the analysis](understand.md). |
| Can English and Spanish share a frozen core? | [COG-EXP-013D](record/COG-EXP-013D.md) passed familiar symbolic templates. | Alternate wording failed. This is not ordinary bilingual comprehension. |
| Is independent training cheaper? | [COG-EXP-014](record/COG-EXP-014.md) recorded mixed resource trade-offs. | The comparison did not establish non-inferiority or a universal efficiency winner. |
| Can a new encoder be trusted on its first try? | The [14F substudy report](../../historical/reports/cognition/e14f/results.md) got 40,820/40,960 paired outcomes right and certified nine of ten encoders, but one encoder was outside its cell limits. | The aggregate hid one component's failure; first-attempt reliability was not established. |
| Can a failed component be repaired? | The [14G substudy report](../../historical/reports/cognition/e14g/README.md) recovered 332 prior validation breaks but introduced two new errors; the [14H substudy report](../../historical/reports/cognition/e14h/README.md) missed exact replay in all 15 terminal records. | No qualifying short learned repair was shown. |

## What changed after MS2?

- **Transfer is not guaranteed.** In the retrospective [COG-EXP-015](record/COG-EXP-015.md) record, perfect French primitive scores did not transfer to the joint task and a direct control also failed. The interrupted mixed study did not answer the question.
- **Independent scaling is narrow.** [COG-EXP-016D](record/COG-EXP-016D.md) assembled Bridge with 2,524,362 installed parameters without joint training and passed its selection rule on familiar tasks. [COG-J-033](record/COG-J-033.md) records why that is composition evidence, not a first-try or independent reliability guarantee.
- **Wording and evidence binding remain limits.** [COG-EXP-017A](record/COG-EXP-017A.md) improved full-rewrite accuracy from 10.82% to 28.58%, while [COG-EXP-017D](record/COG-EXP-017D.md) still made one shared-input error on a narrower task. Neither establishes ordinary reading; [COG-J-034](record/COG-J-034.md) keeps spelling, reference resolution and evidence judgments separate.
- **The passage can dominate the result.** On development data for [COG-EXP-018B](record/COG-EXP-018B.md), supplying correct fields raised paired core accuracy from 16.46% to 80.83%. The confirmation bank remains sealed and [COG-J-035](record/COG-J-035.md) does not treat the intervention as a reader qualification.
- **Predicted improvements failed their locked contrasts.** Token links in [COG-EXP-018X](record/COG-EXP-018X.md) and more situations at fixed exposure in [COG-EXP-018Y](record/COG-EXP-018Y.md) each hurt the primary contrast. Their banks and denominators differ; [COG-J-036](record/COG-J-036.md) keeps them separate.
- **Capacity and compute are different questions.** [COG-EXP-018ZB](record/COG-EXP-018ZB.md) measured throughput, while [COG-EXP-018Z](record/COG-EXP-018Z.md) improved paired fact extraction from 32.34% to 37.76% with width at selected checkpoints; Small led at equal counted work. [COG-J-037](record/COG-J-037.md) retained the smaller reader as the cost reference rather than inferring a capacity threshold; the [evidence check](evidence/18z.md) has the counts.

The [bounded reader decision](record/COG-MS-004-Results.md) allowed progression to [MS5](milestones/ms05.md); it added no measurements. The pilots were synthetic, and agreement between English and Spanish can conceal a wrong answer. No score here substitutes for independent writers, human meaning judgments or a fresh confirmation test. Whether the dominant limit is capacity, language experience or the interface remains open in [COG-J-038](record/COG-J-038.md).

## MS5 preflight

The MS5 preflight separated interface limits from core-training questions:

- [COG-EXP-019A](record/COG-EXP-019A.md) found that the original language components did not preserve every premise in multi-comparison passages, and the installed core did not abstain reliably on indirect comparisons. [COG-J-042](record/COG-J-042.md) therefore stopped fitting a new core.
- [COG-EXP-019B1](record/COG-EXP-019B1.md) recovered comparison premises by splitting sentences but lost familiar reading capabilities. [COG-J-043](record/COG-J-043.md) rejected global sentence splitting as a solution.
- [COG-EXP-019B2](record/COG-EXP-019B2.md) recovered 95.4% of designated paired readings with directed chains in education and 95.6% without, but neither arm cleared every per-start gate at the earlier budget. [COG-EXP-019B2A](record/COG-EXP-019B2A.md) showed that equivalent wording changes record counts without guaranteeing correct premises.
- [COG-EXP-019B2B](record/COG-EXP-019B2B.md) raised macro joint extraction from 94.84% to 99.58% when the same inputs were trained longer; validation selection reached 99.96%. Only two fits met the separate stability rule, and the frozen reader still failed indirect abstention. [COG-J-046](record/COG-J-046.md) keeps duration, selection and stability distinct.
- [COG-EXP-019C1](record/COG-EXP-019C1.md) and [COG-EXP-019C2](record/COG-EXP-019C2.md) did not qualify a direct reader on supplied evidence; the learning-rate schedule beat fixed rate by 88 comparison pairs but no fit met stability. [COG-EXP-019C3](record/COG-EXP-019C3.md) selected explicit equality for a mechanism follow-up, not deployment; [COG-EXP-019C4](record/COG-EXP-019C4.md) qualified the bounded reading reference on 1,789/1,794 comparison pairs across starts under its amended gates.
- [COG-EXP-019D](record/COG-EXP-019D.md) recorded a reversible reading versus two-hop inference swap on 318/320, 320/320 and 318/320 paired assignments, with the same 316 passing across starts. Its four failures were unsupported assertions on disconnected edits. [COG-J-053](record/COG-J-053.md) limits that pass to the tested pair and templates; it is not whole-milestone interchange or ordinary reasoning.
- The [COG-EXP-019E0](../../reports/cognition/ms5e0.md) and [COG-EXP-019E0B](../../reports/cognition/ms5e0b.md) diagnostics separated exact extraction, answer correctness and evidence need. They do not show a general Spanish deficit or tool misuse. The [review](../../reports/cognition/ms5e0-review.md) preserves the rival explanations and controls.
- [COG-J-056](record/COG-J-056.md) records scripted lookup and restoration conformance on retired fixtures, not a learned tool core. [COG-J-057](record/COG-J-057.md) closed the revised E.2 language gate after seven English 18002 premise failures. [COG-J-058](record/COG-J-058.md) found matched endings sensitive to earlier context, and [COG-J-059](record/COG-J-059.md) closed that descriptive investigation without authorizing a repair or reopening the gate.
- The anonymous W0/W1/W2 records are capacity and engineering screens, not learned tool-use findings: [W0 inventory](../../reports/cognition/ms5ew-capacity.md), [W1](../../reports/cognition/ms5ew1.md), [W2](../../reports/cognition/ms5ew2.md), [COG-J-060](record/COG-J-060.md) and [COG-J-061](record/COG-J-061.md). The separate [W3 confirmation](evidence/COG-EXP-019EW3-evidence.md) passed on anonymous combinations, but [18003 failed late stability](../../reports/cognition/COG-EXP-019EW3-report.md). Query copying sufficed for arguments, and no language partner was tested in W3. The later [bilingual handoff](record/COG-EXP-019EB1.md) exercised only four familiar query keys. Exact restoration preserved the reader’s local-answer errors. The E.2 stop stands.

## Conversation stopped before fitting

The [F.0a screen](record/COG-EXP-019F0.md) found identical encoded follow-ups that require different answers after the same history. Other turns retained distinct but incorrect fields. The [counterexamples](../../reports/cognition/COG-EXP-019F0-report.md) concern the frozen input path; they do not test a conversation core or establish a general memory limit.

## Potential papers

The links below are questions and design reviews, not manuscripts or findings. They must not be cited as evidence beyond their linked records.

### When a second fact appears

[COG-EXP-019E0](../../reports/cognition/ms5e0.md) and its [review](../../reports/cognition/ms5e0-review.md) preserve a question about unsupported location facts, answer-only evaluation and evidence coverage. [COG-J-054](record/COG-J-054.md) keeps the result bounded: it is not evidence of a general language deficit or observed tool behavior. The follow-up [COG-EXP-019E0B](../../reports/cognition/ms5e0b.md) found the same error family in English on one start; one positive Spanish singleton panel had 0/128 exact grids but 2,048/2,048 correct symbolic lookups, and all 71 well-typed inventions used keys outside the 16 queried combinations. See [COG-J-055](record/COG-J-055.md) for why representation fidelity and query coverage must accompany answer accuracy.

### Can explicit equality make a small reader more reliable on unfamiliar name pairs?

[COG-EXP-019C3](../../reports/cognition/ms5c3.md) improved the supplied-field comparison task and selected equality for qualification. It did not identify equality as the causal mechanism or establish deployment reliability. A parameter-matched control without explicit matches, independently varied comparison exposure, fresh assignments and new seeds remain required; [COG-EXP-019C4](../../reports/cognition/ms5c4.md) is a separate bounded composition check. The [MS5 evidence index](evidence/ms5.md) links the records and verifiers.

## What hasn't been measured

There is no validated desktop-versus-frontier result here. A fair [Closet Computer Test](roadmap.md#the-closet-computer-test) needs a present-day baseline, whole-system resource accounting and comparable tasks. Parameter count alone cannot answer it. There is also no evidence here for automatic routing, multiple cores working together, persistent memory, conversation, unseen-tool transfer or ordinary independent prose.

[MS5 decision](record/COG-J-053.md) · [Study catalogue](experiments.md) · [Reproduction guide](reproduce.md)
