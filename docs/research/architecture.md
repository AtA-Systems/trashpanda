# What crosses the interface?

A reader turns language into numeric messages. A shared core works on those messages, and a writer turns the answer into language. The input and output languages need not match.

```mermaid
flowchart LR
  E[English encoder] --> I[Input slots]
  S[Spanish encoder] --> I
  I --> C[Shared reasoning core]
  C --> A[Answer slots]
  A --> D[English decoder]
  A --> T[Spanish decoder]
```

In the [v1 implementation](../implementation/cognition.md), tokenization stays in the language modules. The wire carries a floating-point tensor indexed by example, slot and coordinate, plus a Boolean mask marking valid slots. Invalid positions are zeroed. Each partner needs the agreed slot layout and anchor, not just the correct number of coordinates. The monolithic Qwen3 `cognitive-core` recipe is a different model.

## Test an exchange

1. Record answers from a working combination. Keep the core and decoder weights fixed and train a new encoder against the same interface.
2. Compare on paired inputs. Count retained answers, newly broken answers and repairs separately. Test changed facts, changed requests and unfamiliar wording. Check each language direction, not only the pooled mean.
3. Compare with a fresh same-size refit before attributing changes to capacity. Track training work, data, peak memory and latency. If partners need retraining, report that cost rather than calling it a drop-in replacement.

[14F](../../historical/reports/cognition/e14f/results.md) illustrates why looking at individual failures matters. The [question register](record/Cognition-Questions.md) separates interface compatibility from actual task performance. Persistent memory appeared in the [original design](record/COG-J-001.md); its role in a useful model is still open.

[Try the tiny implementation](../getting-started-cognition.md) · [Browse the source](../../src/trashpanda/cognition/) · [Compare findings](findings.md)
