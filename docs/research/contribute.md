# Bring a question, a counterexample or a result

The most useful first contribution needs no GPU. Read the [question register](record/Cognition-Questions.md), [experiment catalogue](experiments.md) and [journal](journal.md), then bring a case where a simpler alternative could pass the test—or a control that would distinguish two explanations.

1. **Make the question concrete.** Post an example in [Discussions](https://github.com/AtA-Systems/trashpanda/discussions), or update the [literature register](../literature/README.md) with the source, version, limitations and experiment it could change.
2. **Agree on the work.** Use the [research issue template](../../.github/ISSUE_TEMPLATE/research.md). Confirm the study owner, base branch, data rights and compute approval. A proposal is not compute authorization.
3. **Freeze before running.** Record the question, alternatives, data rights and splits, seeds, selection and stopping rules, compute cap, checks, failure handling and decision thresholds. Do not edit a protocol after seeing held-out results; record amendments separately.
4. **Leave a usable record.** Include failures, private dependencies, costs, evidence links and exact reproduction boundaries. Follow the [research documentation rules](publishing.md) for filenames and templates.

## GPU execution default

Run independent starts, arms and benchmark configurations **concurrently on the same accelerator** when they fit. Follow the [MS4 18Z precedent](../experiments/cognition-18z.md): keep weights, optimizers, graph buffers, streams, checkpoints and stopping rules independent. Synchronize only at dependencies and evidence boundaries. Measure actual overlap, throughput, memory and numerical agreement; busy time is not arithmetic efficiency. Document an exception before allocation rather than silently serializing work. A compute cap includes setup, verification and release.

For a software fix, start with [tests](../testing.md) and a small regression case. For an evidence check, use [Reproduce](reproduce.md). For illustrations, record the source, permissions and accessible text; keep figures legible without color. See [CONTRIBUTING.md](../../CONTRIBUTING.md) for the repository workflow.
