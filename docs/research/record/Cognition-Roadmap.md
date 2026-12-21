# Modular cognition roadmap at MS2 closeout

[Historical context](../history.md) · [Current brief](../../start-here.md)

[Research journal](../journal.md) · [Experiment reports](https://github.com/AtA-Systems/trashpanda-research/blob/294ea57bf02eac8c28ed1210bcb13bc440013d0d/reports/cognition/README.md) · [V1 epic #69 (closed)](https://github.com/AtA-Systems/trashpanda/issues/69)

**Working hypothesis.** Can independently trained language encoders, a shared
reasoning core and independently trained decoders exchange latent tensors, so
that we can replace, extend or scale one component without retraining the rest?
What capabilities survive that separation, and what does it cost?

[12](COG-EXP-012.md), [12B](COG-EXP-012B.md), [13A](COG-EXP-013A.md), [13B](COG-EXP-013B.md), [13C](COG-EXP-013C.md) and [13C2](COG-EXP-013C2.md) are complete. [13B2](COG-EXP-013B2.md) supplies a structured reference at a fixed budget, not convergence evidence. [13D](COG-EXP-013D.md) passed on familiar wording but failed to generalize to the alternate template. **M2 complete within scope.** [MS2 results](COG-MS-002-Results.md) · [Journal 032](COG-J-032.md). [Journal 031](COG-J-031.md) records the resource trade-off and failed replacement criterion. Full [13E](COG-EXP-013E.md) moves to M3 ([Journal 021](COG-J-021.md)).
The scope decision does not authorize compute or set a release schedule.

## Milestones

| Milestone | Status | Evidence or question |
|---|---|---|
| [COG-MS-001 · Functioning prototype](https://github.com/AtA-Systems/trashpanda/milestone/1) | Complete | [Bilingual prototype](COG-MS-001-Results.md) and [causal-LM comparison](COG-MS-001-Comparison.md). A working pipeline, not a general performance claim. |
| [COG-MS-002 · Integrated language proof of concept](https://github.com/AtA-Systems/trashpanda/milestone/2) | Complete | [MS2 results](COG-MS-002-Results.md): integrated bilingual generation and successful single replacements, not reliable first-attempt manufacture.  |
| COG-MS-003 · Independent extension and scaling | Proposed, not started | How robust are replacements across partners, and which capabilities transfer to a new interface? How do quality and resource use change when one component grows or shrinks? |

[Experiments 1–11 and the 10B–10D follow-ups](../experiments.md)
are supporting studies. Their controlled results do not substitute for M2.

## Experiment sequence

| ID | Question | What would inform the next decision? |
|---|---|---|
| 13D · M2 · complete | Can independently trained English and Spanish interfaces preserve a frozen core’s paired scores? | Primary gates passed; reordered wording failed. [Results](COG-EXP-013D.md). |
| 14E–H · M2 review complete | What explains failed swaps? | [Journal 032](COG-J-032.md): localized payload failures, no qualifying short repair. Extended training was promising but failed exact replay. |
| [Experiment 14](COG-EXP-014.md) · M2 · study complete | How do separate, joint and monolithic training compare? Can one component be replaced without partner retraining? | [Journal 031](COG-J-031.md) · Comparative decisions inconclusive; S passed compute, not exposure, engineering gates. Two Spanish encoder refits failed. |
| [13E](COG-EXP-013E.md) · M3 · deferred | How reliably do refits work with different partners? | Revisit the full two-replica matrix, double swaps and partner interactions at M3 planning using 14’s results. [Journal 021](COG-J-021.md). |
| 15 · M3 | Can a new language inherit existing capabilities? | Freeze the core. Withhold target-language task demonstrations from the new interfaces. Test transfer and original-language retention; compare incremental work with monolithic adaptation. |
| 16 · M3 | Can individual components scale independently? | Vary one component at a time. Map effects on task quality, latency, memory, data needs and retraining scope. |

**Deferred after 13B2:** 13C3’s duration/coverage comparison and 13C4’s recurrence mechanism are not prerequisites for language integration. 13D included the multi-task controls proposed for 13C5. Reopen only if controls or length requirements block the milestone. [Register](Cognition-Questions.md).

**Deferred, not rejected:** 10E (learning when and how far to deliberate).
Revisit if the integrated comparison identifies computation control as a limiting
factor. Persistent memory is outside this POC. Stateless calculator and lookup
tools are in scope where the task warrants them.

## How to interpret “competitive”

Test architectural claims directly: unchanged partner weights, interface
compatibility and retained task performance. Report capability and resource
measurements separately. Set any task-specific acceptance margins **before**
seeing test results and explain whose constraints motivate them. Do not combine
quality, cost and flexibility into a universal score or assume a particular
alternative deployment. [Decision record](COG-J-008.md).
