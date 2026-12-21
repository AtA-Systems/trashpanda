# 008 — Return to the integrated proof of concept

[COG-J-008 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

Recorded: 2026-12-14 UTC · Research direction · Proposed studies, not authorization to train

**Propose 12 next. Defer 10E.** Better control might prevent more loops, but it won't tell us whether someone asking a question in ordinary words can reach the capabilities we measured through structured inputs. Going straight to a larger model comparison could reveal a gap without telling us where it arose.

In [M1](COG-MS-001-Results.md), English answer accuracy rose from 55.75% with learned English input to 73.25% with structured input. The scaffold supplied extra information about structure, and some unfamiliar wording coincided with greater depth. We can't blame the encoder alone.

## Proposed sequence

| Study | What would we learn? |
|---|---|
| **12 · Interface fidelity** | On fresh worlds balanced by task, depth and wording, compare learned and structured inputs with the same core and decoder. Vary the output path separately. [Diagnostic #81](https://github.com/AtA-Systems/trashpanda/issues/81) |
| **13 · Integrated tasks** | Can one core generate answers through independently swapped language modules across tasks, unfamiliar wording and new combinations? |
| **14 · Comparison** | Compare separate training, joint training and a monolithic transformer on the same tasks and data with equivalent tools. Match parameters and compute in separate comparisons. Count intermediate labels and all training stages. |
| **15 · Language extension** | Freeze the core. Can new interfaces inherit skills without target-language task demonstrations? Measure original-language retention and compare adaptation costs. |
| **16 · Independent scaling** | Grow or shrink one part at a time. Track quality, latency, memory, data and which partners need retraining. |

If only learned inputs fail in 12, trace what they lose. If both paths fail together, isolate the core and decoder. If they work comparably well, proceed to 13. Extension and scaling depend on an integrated demonstration.

## What would make it worthwhile?

A service supporting 80 languages might value adding a language with few task examples. A device running one language might care more about peak memory for that one path. Compare multilingual models and adapters too, not just 80 separate models. Report quality, resources and retention separately; justify any acceptance margin for a specific use **before** testing.

Return to [adaptive computation #82](https://github.com/AtA-Systems/trashpanda/issues/82) and 10E if computation control limits integrated performance. Revisit [alignment](COG-J-004.md) if new partners disagree about meaning. [Persistent memory #80](https://github.com/AtA-Systems/trashpanda/issues/80) remains a separate question: distinguish deciding to read, finding the right record and using it. Stateless calculator and lookup calls can stay in scope without reopening memory yet.

[Previous](COG-J-007.md) · [Journal](../journal.md) · [Register](Cognition-Questions.md) · [Tracking issue #69](https://github.com/AtA-Systems/trashpanda/issues/69)
