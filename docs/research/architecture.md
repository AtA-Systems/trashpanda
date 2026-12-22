# What crosses the interface?

Trashpanda gives three parts distinct jobs: a language-facing reader, a shared reasoning core and a writer. We use English and Spanish to test whether the same interface can be reused across tasks and cores.

```mermaid
flowchart LR
  R[Reader / encoder] --> I[Input slots]
  I --> C[Shared reasoning core]
  C --> A[Answer slots]
  A --> W[Writer / decoder]
  R2[Second reader] -. controlled swap .-> I
  W2[Second writer] -. controlled swap .-> A
```

In the [v1 implementation contract](../implementation/cognition.md), tokenization stays in the language modules. The wire carries a finite floating-point tensor indexed by example, slot and coordinate, plus a Boolean mask marking valid slots. Invalid positions are zeroed. Each partner needs the agreed slot layout and frozen anchor, not just the correct number of coordinates.

## What performance means here

Performance asks two questions at once: does the complete system give the right answer, and what does that answer cost? A study should pre-specify a panel for task quality by route and failure type, uncertainty, end-to-end latency (how long one answer takes), throughput (how many answers finish per second), peak RAM/VRAM, active and installed parameters, training work, data exposure and total compute. When alternatives are evaluated, hold the task, hardware and accounting fixed across a same-size monolith, a translation-plus-core pipeline and a same-size modular refit. Report adaptation cost when a replacement needs partner retraining; that is not a drop-in swap.

## Test an exchange

1. Freeze the core, writer and wire. Train one new reader against the same interface, or freeze the reader and core while training a new writer. Record the exact anchor, data identity, split, seed, stopping rule and resource cap.
2. Evaluate paired inputs that change facts, requests and wording. Count retained answers, newly broken answers and repairs separately; report every route, not only the pooled mean.
3. If the study includes alternatives, use a fresh same-size refit and the named non-modular alternatives. Track training work, data exposure, peak memory, latency and throughput. If the partners need retraining, include that cost and state the boundary it crossed.

An interface-compatible tensor is not proof of useful reasoning. The [two-roads failure](understand.md) shows why counterfactuals and per-case failures matter. See [limits and negative results](findings.md), then follow the [roadmap](roadmap.md) through the planned progression.
