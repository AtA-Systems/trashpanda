# 002 — A working bilingual prototype, an ambiguous comparison

[COG-J-002 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

Recorded: 2026-12-14 UTC · Retrospective reconstruction

[Milestone 1](COG-MS-001-Results.md) connected controlled English and Spanish inputs and outputs through one recurrent core. Across three training seeds and four language directions, semantic accuracy averaged **66.56%** within the training depth range and **55.60%** on the full test. The first figure missed the original 80% target. That target was a provisional guess without a measured baseline; the milestone was a functioning prototype.

The [full-test comparison](COG-MS-001-Comparison.md) put the prototype between two separately trained versions of a small causal language model:

| System | Semantic accuracy |
|---|---:|
| Language model without retrieval | 50.42% |
| Modular prototype | 55.60% |
| Language model with retrieval | 76.69% |

Half the episodes involved memory. The prototype made **no reads** on memory tasks and answered “unknown” even when evidence existed. The retrieval-enabled model scored 99.04% on those tasks. Similar parameter counts did not equalize access to useful evidence or training compute. The ranking alone couldn't tell us whether separating language from reasoning helped.

Replacement modules cost only 0.25–2.67 percentage points on average, depending on the part. But two versions can agree because both fail. A simpler, high-accuracy task would make the damage from a swap easier to see.

[Previous](COG-J-001.md) · [Journal](../journal.md) · [Next: replacing parts](COG-J-003.md)
