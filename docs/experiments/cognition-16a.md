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

## Execution decisions · S16A, 2026-12-19 UTC

The following fixes the run before T4 allocation. Use three verified 13D separate-bank parents (13100–13102); read the installed weights only. The new draw uses the same operations, grammar and row counts but **not identical fact distributions**. To avoid reconstructing any historical panel, graphs return to the root at one terminal edge, and three-key assignments repeat one value. These are legal final destinations/assignments with two distinct queried answers. This deliberately differs from the historical all-distinct generators. Measure the installed system on the same new worlds; do not compare absolute scores directly to 13D or claim unrestricted historical novelty. Keep two-hop four-label sets with index sum divisible by four for test only. For each of the four tasks use 32 validation and 128 test pairs on distinct facts, excluding both from all training draws. Seed 160042; all 15 see identical streams, so there are three parent blocks, not 15 independent data samples.

Use separate-bank frozen anchor inputs, no memory, fixed depth eight, matched core objective including intermediate state and read supervision, FP32 AdamW (0.0003, weight decay 0.01, clip 1). Each update has two pairs per task. Use the historical training-only masked row in the second pair of each two-hop group. The installed reference is not a fresh refit. Every 250 updates record structured validation loss and both-correct anchor readout. Target 10,000 per fit; then extend all together by 1,000 while any member's most recent four validation windows improve on the previous four by more than two accuracy points or loss falls by more than max(0.002, 5% of previous mean). This is a progress rule, not proof of convergence. Never select on terminal scores. Compare terminal fits at equal exposure, and separately at the largest whole update up to the counted work of 10,000 width-64 updates (PyTorch math-attention FlopCounterMode forward/backward of the 16-example loss, excluding frozen input preparation and optimizer). This latter comparison includes very early wide fits, not their asymptotes.

One T4, 12 hours including setup, saving and release. Pilot all fits on disposable tensors, verify next-step recovery, reset weights and optimizer and verify a private pilot round trip before training. Forecast remaining shared training time at 250/1,000/2,000 updates per member. At 5,000 save optimizer state if budget permits; at termination retain weights and measured histories. Protect time for persistence and release; a budget stop below target is incomplete, not a scaling failure. No dedicated inference benchmark this run: report cohort wall time, parameter inventories and peak GPU memory. No conclusion about isolated latency or throughput.

### Recovery amendment · 2026-12-19 UTC

The initial T4 disappeared after 1,100 confirmed updates per fit, before its first training save. The disposable pilot contained no study progress. The authorized restart repeats only the lost work, from the same seeds, input order and partner identities. Record that overhead separately; do not pool the lost run as additional seeds. The original deadline of 2026-12-20 08:38:01 UTC includes all replacement sessions, transfers and release. One T4 at a time.

Replace the initial 5,000-step checkpoint schedule with a first full save at **250**, then every **500** steps and at termination. Keep the two most recent committed training boundaries in private Google Drive. The controller stages transfers in RAM, checks sizes and SHA-256, verifies the published shards, commits the manifest last and only then acknowledges the worker. No persistent local training checkpoint files. A pilot save never displaces a training save. On interruption restore all 15 models together with their heads, AdamW moments and step counters, matched-compute snapshots, validation history and deterministic next-batch cursor from one complete generation. No dropout or stateful training sampler is used. Terminal evaluation can resume from finished weights without refitting. Do not extend the clock or alter the scientific comparison after a disconnect.

### Review before scoring · 2026-12-19 UTC

A plateau is a decision point, not an automatic claim of convergence. Preserve the original cohort rule and minimum for identifying when to pause. At that boundary, retain all 15 optimizers, release the device and review validation curves before choosing to continue or score. Only an explicit decision tied to the reviewed generation may open the final test. The worker change from `9774f6a` does not change the model, training data, optimizer, seeds or deadline. Use the verified predecessor boundary for handoff; discard any uncommitted work, not the saved progress.

For monitoring only, compare the most recent four 250-step windows with the four before them (shorten both equally when history is limited). For each loss, require a change larger than max(0.002, 2% of its earlier mean) to call a direction. Both falling suggests learning. Falling training loss and rising validation loss flags possible overfitting. Both flat with no more than two points of paired accuracy change suggests a plateau after at least four observations. Describe the recent mean as high (≥95%), middle (80–95%) or low (<80%); otherwise label mixed or early. Show latest structured paired validation accuracy out of 128; this is not the final bilingual score. These descriptive labels do not select weights or stop individual models.

### Early close decision · 2026-12-19, before test scoring

After review of training and validation (including bilingual validation for widths 64–512), the investigator closed this comparison early for a short scaling study. Freeze **all 15** fits at update 3,000 (48,000 presentations each), generation 2005. This supersedes the original minimum for this readout only. The 10,000-step plan was not completed; no claim of convergence or post-test continuation. No changes to optimizer, LR, seeds, tasks or evaluator. Compare all three installed references and all refits on CPU using the original six routes and 128 pairs/task. Report the four available counted-work snapshots separately (128: 2,862; 256: 771; 512: 200; 1024: 51). Width 64 did not reach 10,000: no matched score for it, no interpolation or substitution. Keep paired flags private. Summarize language routes separately from structured inputs.

For reproduction from an authorized checkpoint, use `scripts/s16_final.py` with the parent state dicts, verified checkpoint payload loader and an empty private output directory. Pass the same training metadata and full checkpoint plan. Disable transformer fastpath as in training. The CPU run uses two threads, no fitting or CUDA. The short study uses the same deterministic panel generation and score functions as `scripts/run_s16.py`.

Verify the resulting report with `python scripts/s16_summary.py INPUT.json OUTPUT.csv`. This checks 30 model snapshots × four tasks × six directions and exports counts without the private per-pair flags. Compare gains and losses only on the same questions, direction and parent; the four language routes share the same 512 pairs and do not constitute independent samples.
