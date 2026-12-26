# Recovery and fitting of a small arithmetic adapter

Owner: [COG-EXP-025](../research/record/COG-EXP-025.md)

## Question and scope

Can we fit an update to the middle of the frozen Instruct checkpoint and recover it exactly after a process interruption? This is a training feasibility check, not evidence of a benchmark gain or an independently pretrained core. No evaluation examples, external training corpus or model calls other than local T4 training and verification. The authorized window ends 26 December 2026 at 15:17 UTC. One T4 only; allow up to 45 minutes per attempt including provisioning, transfer and verification. Preserve failed attempts; no partial success. Stop on nonfinite loss, repeated gradient overflow below the fixed scale floor, resource failure, missing durable acknowledgement, or inconsistent recovery. No automatic relaunch of a completed attempt.

## Fixed setup

Use [III](COG-EXP-022-protocol.md) and the same pinned Apache 2.0 checkpoint. Freeze all pretrained parameters. Add rank-two FP32 residual projections to query and value in blocks 9–26 inclusive. Only the 368,640 adapter parameters are trainable. FP16 base, no quantization. Synthetic data from `scripts/ms8_fit.py` uses three multiply-add and remainder operations per question. Teacher-force worked steps and final answer, excluding prompt tokens from loss. AdamW, learning rate 0.0003, one example per successful update, gradient norm limit 1, initial loss scale 256. Seed 42. Deterministic algorithms, math attention, activation checkpointing. The last training loss is not a held-out score.

## Recovery pilot

Treat the two paths below as a single paired pilot. On the same T4, with pinned software and new Python processes, compare 16 uninterrupted updates with the same plan stopped immediately after update eight and restored for updates 9–16. The reference and interrupted path have distinct storage namespaces. Persist each eight-step boundary off the training VM, verify the SHA-256 and require acknowledgement before continuing. Restore the interrupted path from its verified durable copy. The serialized bundle must be smaller than 10 MiB and contain the plan, step, adapter weights, optimizer, gradient scaler and both RNG states. Demand exact equality of the final structured states including every tensor, not equal archive bytes. Compare the intermediate states too. Record whether these checks ran; missing checks do not pass. Recovery applies only to this tested setup.

## Fit gate

Only after a verified and separately recorded pilot pass, start a fresh 64-update plan from the frozen base, not the pilot weights. This uses the same generator and first 16 examples followed by 48 more. Persist and verify every eight steps. Keep the final step, no loss-based selection. Record plan, input and output fingerprints, environment, runtime, recovery and costs. Later performance comparisons require a separate registration with matched controls; do not score on the training examples.

## Portable replay

Use the [AIME runtime](COG-EXP-022-protocol.md#replay). Run `python -m scripts.ms8_fit reference --combo III --steps 16` and `python -m scripts.ms8_fit interrupted --combo III --steps 16 --stop-after 8`, then `python -m scripts.ms8_fit resumed --combo III --steps 16 --resume FILE --sha256 DIGEST` using the recovered eight-step file. Use a durable output filesystem or call `fit` with a synchronous `checkpoint` callback that verifies the saved bytes and raises on failure. Compare `restore` results recursively, using exact tensor equality. After the gate, `python -m scripts.ms8_fit final --combo III --steps 64` reproduces the fit. Do not publish personal infrastructure, credentials or private recovery URLs.
