# Can we retrain selected channels of a 14B coding model on one T4?

Owner: [COG-EXP-032](../research/record/COG-EXP-032.md)

## Question and decision

Can we selectively replace part of an existing feed-forward block, train the replacement and recover the full optimization state after interruption? This is a training and recovery study, not an engineering benchmark. Train the strongest intact deployment from [paired maintenance](COG-EXP-031-protocol.md), not the weaker hybrid. Evaluate only final checkpoints in a separately registered, fresh, paired engineering study. Do not select a checkpoint using held-out accuracy or the probe curves.

## Matched arms

Use C14, Qwen/Qwen2.5-Coder-14B-Instruct `aedcc2d42b622764e023cf882b6652e646b95671` with the [existing NF4 loader](../../scripts/ms8_large.py), one Tesla T4, no CPU model offload. Freeze all original weights. Change only the last (zero-based 47) SwiGLU MLP. All three [interventions](../../scripts/ms8_recycle.py) have 568,320 trainable FP32 parameters and FP16 residual outputs. No other layers learn. In order:

1. **target:** zero 37 of 13,824 intermediate channels after the gate and up product. Add a 37-channel replacement with new gate, up and down slices. Gate and up start as seed-42 Gaussian weights scaled using the RMS estimated by a 16-position Gaussian input probe; down starts at zero. This replaces active capacity, not physical storage: the masked original NF4 weights remain allocated.
2. **random:** identical replacement and initialization with 37 positions sampled without replacement by Python `Random(42)` instead of saliency selection.
3. **lora:** no mask. Rank-ten low-rank residuals on all three projections, random input factors and zero output factors, unit multiplier. Same trainable count, not the same function class or compute cost.

For target selection, differentiate teacher-forced assistant cross-entropy through the frozen output head, final norm, residual and down projection. Compute each channel’s mean absolute activation times activation gradient across answer positions. Normalize each example’s vector to unit sum. Rank by mean normalized score on nine short Portuguese, Japanese and factual examples minus the mean on eight calibration coding prompts. Take the 37 highest, breaking ties by smaller index. Saliency is a proxy for local sensitivity, **not** a language label or proof of expendable knowledge. The two formulations of an issue are paired, not independent.

## Data and optimization

Use [36 original maintenance issues](../../scripts/ms8_traincases.py). The first 32 supply training pairs; the last four supply selection pairs only. Both plain and negative requests use the [same two-module contract](COG-EXP-030-protocol.md) and one reference completion with two fenced blocks. Never train on hidden tests. Validate starters and references in isolated WASI only. No evaluation issues in this training panel. Authored examples do not establish absence of semantic overlap with pretraining.

[Runner](../../scripts/ms8_specialize.py): native chat template, no truncation, one prompt per update, all 64 once in seed-42 shuffled order. Use assistant tokens including EOS only. Capture the frozen residual and normalized input immediately before the last MLP, then recompute that MLP and the final norm and head in chunks of at most 16 labels. Accumulate the mean loss for one response before each AdamW update (learning rate 0.0005, default betas and epsilon, weight decay 0.01, no scheduler, no foreach, global gradient norm clip 1). No stochastic training path after initialization. Require finite loss and gradients. Record example order, target lengths, loss, gradient norms, elapsed time and peak allocated memory. No early stopping by quality.

Report mean per-example assistant NLL on nine distinct fixed probe pairs in `PROBE` (three Portuguese, three Japanese, three facts) for stock, initial intervention and step 64. Checkpoints also store intermediate measurements. An exact translation target admits alternatives; a tiny change in NLL is not evidence of language loss or transfer. Training loss alone cannot establish improved engineering. A later claim of useful selection requires held-out gains over stock, random and low-rank alternatives, not just recovery from the mask.

## Recovery gate and limits

First run a separate **target pilot** with a 16-step plan. Stop after eight updates, verify the complete checkpoint off the VM, restore in a fresh process and finish to 16. Compare with an independent uninterrupted 16-step process at both steps 8 and 16. Require exact structured equality including all tensors, optimizer moments, indices, probes, step, source identity and losses. Archive hashes need not match across equivalent serializations. A mismatch or incomplete reference blocks subsequent training. No pilot weights enter a main arm.

Run each main arm from scratch only after verified publication of its predecessor. Every eight updates require a closed checkpoint below 10 MiB, off-machine storage, byte-for-byte retrieval and SHA-256 verification before proceeding. Validate plan, cursor, weight and optimizer state on restore. Keep checkpoints and private transport metadata out of Git. Stop on invalid state or unverified storage. Only a verified boundary may resume interrupted training, after reporting the attempt; do not repeat completed work. Allow at most three backed-off transient retries within the original 60 minutes per pilot or arm, including loading, release and verification, never past 26 December 2026 15:17 UTC. A failed pilot is not authorization for a changed rerun.

## Portable replay

Use Python 3.13, PyTorch 2.14.1+cu130, Transformers 4.57.6, bitsandbytes 0.49.2, Accelerate 1.16.0. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `PYTHONHASHSEED=0` before starting Python. Use the WASI dependencies in the maintenance protocol for fixtures. Run `python -m pytest -q tests/test_ms8_{traincases,recycle,specialize}.py` after WASI setup. On T4 invoke `scripts.ms8_specialize.fit(directory, plan(arm, steps), checkpoint=publish)` with a fresh directory and a blocking callback that copies the file at receipt `path` to independent storage and verifies the returned bytes against `bytes` and `sha256`. For the pilot use `arm='target'`, `steps=16`, `stop_after=8` on the interrupted branch, then pass `resume=restored_path, sha=verified_sha256` without `stop_after` in a new process. Use `restore(path, sha, spec)` for comparisons. For main arms use 64 steps. No personal controller or storage provider is required.
