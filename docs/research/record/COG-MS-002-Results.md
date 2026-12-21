# COG-MS-002 · Integrated bilingual proof of concept

[Historical context](../history.md) · [Current brief](../../start-here.md)

**Complete · 17 December 2026 UTC** · [Milestone 2](https://github.com/AtA-Systems/trashpanda/milestone/2) · [Decision and exceptions](COG-J-032.md) · [Evidence and reproduction](https://github.com/AtA-Systems/trashpanda-research/blob/294ea57bf02eac8c28ed1210bcb13bc440013d0d/reports/cognition/ms2/README.md)

A shared reasoning core answered questions through separately trained English and Spanish encoders and decoders. In the tested setting, we could exchange an individual language component without retraining its partners. That is the capability MS2 establishes. It does **not** establish that any new component will work on its first attempt.

## What worked, and where it stopped

- **Integration.** [13D](COG-EXP-013D.md) passed its primary gates on the familiar wording. Reordering the wording broke generalization. The result is about four symbolic tasks and controlled templates.
- **Resource trade-offs.** [14B/C](https://github.com/AtA-Systems/trashpanda-research/blob/294ea57bf02eac8c28ed1210bcb13bc440013d0d/reports/cognition/e14pc/README.md) compared separate, joint and monolithic training. Separate training passed the matched-compute engineering gates but not the matched-exposure gates. Neither comparison resolved formal non-inferiority. There is no general cost winner.
- **Single swaps.** [14D](https://github.com/AtA-Systems/trashpanda-research/blob/294ea57bf02eac8c28ed1210bcb13bc440013d0d/reports/cognition/e14pc/README.md) failed on two Spanish encoders. [14E](https://github.com/AtA-Systems/trashpanda-research/blob/294ea57bf02eac8c28ed1210bcb13bc440013d0d/reports/cognition/e14e/README.md) localized a fact-slot problem; 131 of 150 fresh refits certified, all 131 integrating within the validation limits. This did not predict perfect first-attempt performance.
- **Prospective check.** [14F](https://github.com/AtA-Systems/trashpanda-research/blob/294ea57bf02eac8c28ed1210bcb13bc440013d0d/reports/cognition/e14f/results.md) retained 40,809 correct pairs, broke 87 and fixed 11, leaving 53 wrong. Nine of ten encoders certified. One English encoder accounted for 81 breaks and all four individual cell violations. The 99.66% aggregate paired accuracy does not override the **failed** rule. One-hop was retention; many lookup edits had appeared in training.
- **Localization and repair.** [14G](https://github.com/AtA-Systems/trashpanda-research/blob/294ea57bf02eac8c28ed1210bcb13bc440013d0d/reports/cognition/e14g/README.md) recovered 332/332 original branching validation breaks by replacing one latent payload, introducing two new errors. Reversing the intervention reproduced 325. [Short learned repairs](https://github.com/AtA-Systems/trashpanda-research/blob/294ea57bf02eac8c28ed1210bcb13bc440013d0d/reports/cognition/e14g/repair.md) succeeded on none of nine failure treatments. Locating a defect is not the same as knowing how to train it away.
- **Longer training.** [14H and CPU audit](https://github.com/AtA-Systems/trashpanda-research/blob/294ea57bf02eac8c28ed1210bcb13bc440013d0d/reports/cognition/e14h/README.md) found all three primary extensions within numerical limits on familiar validation. **Formal result invalid:** all 15 terminal records missed exact same-device replay. The largest metric difference was 1.86 × 10⁻⁹. No certification decision changed. The specific GPU cause remains unverified. No repair was promoted.

## What moves forward

[Repeated refits and double swaps](COG-EXP-013E.md), language inheritance and independent scaling remain proposed M3 questions. Reliable manufacture needs fresh attempts with a prospective stopping and cost rule, not a certified-only subset of these data. See the [question register](Cognition-Questions.md) and [roadmap](Cognition-Roadmap.md). No new training or integration into software `main` is authorized by closure.
