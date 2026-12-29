# Do additional training passes improve executable fixes?

Owner: [COG-EXP-043](../research/record/COG-EXP-043.md)

## Question

Compare fixed first- and eighth-epoch checkpoints from [training duration](COG-EXP-042-protocol.md) on the same twelve validation issues. No issue enters gradient updates, but their reference likelihoods were already inspected. This is an exploratory execution check, not an untouched replication. Compare each intervention at 512 versus 64, then each endpoint versus stock, and targeted replacement versus copied, random and LoRA at matched steps. Do not select a checkpoint using the validation curves. Report counts rather than claiming general superiority from one seed.

## Design

Run stock, target64, target512, copied64, copied512, random64, random512, lora64 and lora512 separately, in order. Use the 032 step-64 bundles for target, random and LoRA, the 042 interrupted copied step-64 bundle (verified against uninterrupted training) and the four final step-512 bundles. Require the SHA-256 of each published receipt’s corresponding checkpoint, matching arm, plan and cursor. Reuse the exact trainable tensors; all original NF4 weights stay frozen. Copied uses the same replacement architecture and indices as target, with different initialization. Compare on one T4 at a time, stock C14 native chat template, seed 42, left-padded batches of four, greedy decoding, EOS or 1,024 new tokens. No feedback, repair or answer selection. Both wordings per issue, plain first, source order. Require identical initial token fingerprints across deployments.

## Measurement

Primary count: issues passing the full public and hidden suite on both wordings. Give paired wins, losses and ties for the duration comparison. Report plain and negative public and full counts, caps, format and syntax failures, hidden regressions, timing and peak allocation. Inspect the first public pass failing hidden tests and the first paired gain and loss for duration where available, in source order. Use the [maintenance parser and isolated WASI limits](COG-EXP-030-protocol.md); never execute generated Python natively. Regrade all 24 responses twice on a separate controller. No partial scores. Keep raw answers and checkpoints private.

## Replay and limits

Use the 042 pinned environment and the [runner](../../scripts/ms8_dosegen.py). Run `python -m scripts.ms8_dosegen --arm stock` or supply a trained arm with `--checkpoint PATH --sha SHA256`, redirecting stdout to a private JSONL file. Call `scripts.ms8_dosegen.receipt(path, arm, sha, prompt_sha256=stock_hash)` with Wasmtime 51.0.0 and verified WASI assets. For stock omit the hash and use `sha=None`. Allow 90 minutes per configuration including setup, release, grading and recovery. Never launch without a full budget before 26 December 2026 15:17 UTC. Only transient failures before inference permit up to three retries with exponential backoff from 60 seconds, within the original deadline and after separate verified publication. Do not repeat completed work.
