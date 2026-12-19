# Experiment 16A · Independent reasoning-core scaling

[MS3 roadmap](../roadmap/modular-cognition.md) · [13C](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-013C) · [13D](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-013D)

Design for discussion, not a frozen protocol. How much quality, training work and inference cost do we gain or lose by changing only the reasoning core behind the same bilingual interfaces?

## Comparison

Use the integrated 13D design, not the structured-only endpoints of 13C. For each of three independent bilingual systems, freeze the English and Spanish encoders and decoders, tokenizers, structured anchor, validity masks policy and external slot layout. Preserve the installed core as a reference. Train five fresh cores per system, including a fresh baseline: **15 fits**. Pair the training examples and order within a system. Compare size effects to the fresh 256 refit, and deployment changes to the installed core. Keep every fit.

Hold the wire at 32 input and 32 answer slots of width 256, with 32 working slots, four attention heads and eight recurrent steps. Vary internal width and keep feed-forward width at four times that width **only in the new core**. Count its adapters as part of it. A training-only state classifier scales with the hidden state and is not shipped with the core.

| Internal width | Core parameters | FP32 weights (MiB) |
| ---: | ---: | ---: |
| 64 | 180,674 | 0.69 |
| 128 | 524,418 | 2.00 |
| 256 | 1,703,426 | 6.50 |
| 512 | 6,027,522 | 22.99 |
| 1024 | 22,540,034 | 85.98 |

These are model inventories, not measured peak memory or quality. Check the wiring from the checkout with `OMP_NUM_THREADS=1 PYTHONPATH=src uv run --no-sync python -m pytest -q tests/test_cognition_core.py -k research_core_widths` in a provisioned development environment. The fixture uses random weights and invented inputs, not MS2 artifacts.

## Single-T4 execution

Train all 15 fits concurrently on one T4, not one parent at a time. Use one process with a separate CUDA stream and optimizer per fit. Share only immutable inputs and frozen components within each parent. Synchronize at matched reporting and checkpoint boundaries. Record the actual cohort wall time; GPU scheduling may serialize individual kernels. Do not attribute that shared time to isolated model latency.

Before fitting, exercise all 15 together on disposable inputs through backward and AdamW state creation. Measure peak allocated and reserved GPU memory. If needed, reduce microbatch size across the cohort while accumulating the same examples per update and clipping once per update. Do not silently drop widths, split into sequential groups or allocate a second device. Benchmark inference one model at a time.

## Readout

- Train with the existing separate-bank structured inputs and frozen answer interface. Evaluate the same fresh examples through structured input and through both language encoders. Decode each result in both languages without repeating reasoning. Use the familiar wording for lookup, one-hop and early/late two-hop tasks. Report both-questions-correct accuracy by task, direction and parent, including paired losses and gains relative to both references.
- Compare checkpoints at equal presentations and separately at equal counted training compute. Show validation curves and time to common quality alongside terminal scores. If accuracy saturates, report cost differences rather than adding harder tasks mid-run. If the refit struggles, show that result separately from the size contrasts.
- On one hardware type, measure training time, peak memory, warmed batch-one latency and fixed-batch throughput for the core alone and the integrated path. Check frozen partner weights before and after. Poor performance with unchanged partners is a result; changing partners during a comparison invalidates it.

## Decisions before fitting

Confirm that complete, permitted 13D partner bundles are available and match their recorded identities. If not, decide whether to establish new bilingual reference systems under the MS2 design; label them as new, never as recovered originals. Do not reuse historical scored panels. Verify fresh data support, and distinguish familiar retention from previously unseen examples. Fix the training schedule, compute and exposure checkpoints, validation stopping rule, timing procedure and budget before training. No historical experiment needs to be rerun to inspect the interface.
