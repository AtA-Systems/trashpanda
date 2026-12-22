# Start here

Can we replace one part of a model without retraining the rest—and still get good answers at a reasonable cost?

Trashpanda studies performant modular architecture: a model made from parts that can be trained and changed independently. A reader turns input into a shared representation, a reasoning core works with that representation, and a writer turns the answer back into an output. English and Spanish are one controlled test case for the interface, not the research target.

## The idea in plain language

Suppose a reader has learned how to turn a question into a fixed packet for the core. You replace that reader with a smaller one. Matching the packet’s shape is a start, but it is not enough: the replacement must preserve the facts and the question the core needs. If it gets familiar examples right by dropping a distinction, the assembled model can look successful while failing as soon as a fact or request changes.

That is why the research treats performance as more than a score. A useful system should give good answers with reasonable uncertainty, response time, throughput, memory use, training effort, data exposure and total compute. [See what crosses the interface](research/architecture.md).

## What to look for

The key evidence is not only whether a part connects. It is whether a controlled replacement keeps designated answers intact, exposes newly broken cases, survives changed facts and requests, and reports the cost of getting there. The [limits and negative results](research/findings.md) page is the best place to see where the current evidence stops.

The [roadmap](research/roadmap.md) shows how the question is being narrowed through milestones. The [reproduction guide](research/reproduce.md) explains which stored measurements you can check without training.

## Join the work

Bring a shortcut, counterexample, matched alternative or measurement question to [Contribute](research/contribute.md). No specialized hardware is needed to find a weak claim or suggest a better control.
