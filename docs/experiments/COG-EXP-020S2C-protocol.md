# MS6 · Patient continuation on the same 10M streams

Owner: [COG-EXP-020S2C](../research/record/COG-EXP-020S2C.md)

## Scope

Separate follow-up to [fixed exposure](COG-EXP-020S2-protocol.md), not either 100M arm. [Authorization](../research/record/COG-J-079.md): one T4 with concurrent workers, at most six additional hours including allocation, transfers, interruptions and release. One absolute controller deadline, no automatic renewal or replacement. No fresh data, 100M files, public weights, human qualification, architecture search or standalone benchmark. Prior prose screens remain failed. The private [automatic 10M](../research/evidence/COG-EXP-020S2-evidence-amendment-03.md) manifests and validation files are unchanged.

Restore all twelve [verified step-610 checkpoints](../research/evidence/COG-EXP-020S2-evidence-amendment-05.md) for readers and writers, English and Spanish, seeds 11/23/47. Preserve them unchanged. Resume model, AdamW moments, step, scaler and the post-warmup learning rate. Replace the constant schedule as below. No scaler growth probe above its restored scale; stop on nonfinite loss, gradients or skipped update. Keep the S2 batch, optimizer and objectives. Loop the same 610 batches in order; derive new masks by absolute update, language, role and seed. Concurrent threads use separate CUDA streams and private models. Bound simultaneous GPU work for memory safety; interleave short blocks fairly, never entire models. All initialization precedes training; no dropout, random sampler or shared mutable RNG in updates. Do not pool starts for selection.

## Adaptive rule

Use exactly the S2 primary fixed validation panel (1,024 windows, primary bits per target byte, lower is better); no word diagnostics or semantic probes for selection. Start with each model's own recorded step-610 score. Check every 125 more updates. Select the lowest raw validation score, breaking ties toward the earliest. Track the trailing mean of three checks, including the baseline until it rolls out. Once three readings exist, an improvement of at least 0.002 bits per byte over the patience reference resets staleness and updates that reference. A new raw best also restarts the final confirmation window.

Five stale checks halve that model's rate from 0.0003 through 0.00015 and 0.000075 to 0.0000375. Reset staleness on each reduction. Never stop at the first plateau. At the floor require ten consecutive stale checks, at least ten checks since the last raw best, a range no greater than 0.5% of the mean over the final six raw readings, and a difference between their first and last three means no greater than 0.15% of the six-check mean. A later material gain resets patience even after rate reductions. Report new bests after reductions, regression from the best and any terminal instability. This is operational validation convergence, not proof of a global optimum. A plateau far above the best can indicate overfitting; retain both states.

## Accountability

Checkpoints include the absolute step, cyclic cursor, source identity, complete optimizer, scaler, adaptive history and selection state. Confirm durable off-instance storage before advancing. Keep the best and most recent independently; retain the original if never bettered. Record per-model training loss, validation trace, rate, updates, masks by deterministic recipe, throughput and peak memory. The controller may drain early for transfers and release. Report any interrupted or budget-limited model as **unfinished**, never converged by elapsed time. No automatic continuation into a different corpus tier. Repeated validation here is selection data, not independent evaluation. More passes over the same bytes do not add new source material.
