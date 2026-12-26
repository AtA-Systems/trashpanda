# Does longer training improve held-out maintenance likelihood?

Owner: [COG-EXP-042](../research/record/COG-EXP-042.md)

## Question and limits

The [first fits](COG-EXP-032-protocol.md) saw only one epoch. Compare steps 64 and 512 on the same data. Separately compare fresh replacement against training copies of the selected donor slices. This tests duration and initialization, not extra unique data, broader layer coverage or memory reclamation. It is not a functional correctness benchmark. Do not choose a generation checkpoint by looking at validation curves.

## Matched fits

Use the [032 model, seed, optimizer, selection, answer alignment and precision](COG-EXP-032-protocol.md) unchanged: one T4, frozen Qwen2.5-Coder-14B-Instruct NF4, block 47 only, 568,320 FP32 trainables each. Continue `target`, `random` and `lora` from the respective [published step-64 identities](../../reports/cognition/COG-EXP-032-report.md), including AdamW state, order history and losses. Never train these first epochs again in this campaign. `copied` takes only the target indices from that bundle. Initialize a fresh optimizer and replace those 37 channels with copies of the frozen NF4 gate/up rows and down columns, dequantized to FP16 then promoted to FP32. The frozen originals remain masked and allocated. Separate accumulation and rounding can change the initial prediction; measure rather than assume equality with stock. This is not an in-place modification of packed weights.

The [runner](../../scripts/ms8_dose.py) caches detached FP16 residuals and normalized inputs at assistant positions before the last MLP. Recompute the last MLP, norm and output head. Keep all 64 training prompts from the original 32 issues. Each zero-based epoch uses `order(42 + epoch)`, one example per update, eight epochs total. That is 37,456 supervised token exposures per full trajectory, not 37,456 unique tokens. Keep the four selection issues out of training and validation.

## Endpoints

At stock, initial intervention and steps 64, 128, 256 and 512 record per-example mean assistant-token negative log likelihood (NLL, natural logarithms, EOS included) on training, [12 new issues](../../scripts/ms8_dosecases.py) with two wordings each, and the nine original off-task probes. Initial means step 64 for continuations and step zero for copied. The 24 validation requests are disjoint from prior training and evaluation prompts. No validation gradients, stopping or checkpoint selection. Broken starters and reference fixes are checked with the existing isolated WASI grader only.

Primary descriptive contrast for each arm: validation NLL at 512 minus 64, averaging the two wording differences within each issue then averaging twelve issues. Report number improving, ties and worsening, training and probe means, copied versus target at both endpoints, plus stock and control comparisons. A negative validation difference favors longer training for reference prediction only; a training decline with flat or worse validation suggests memorization. A single reference is not the only correct program. One seed, one random selection, repeated templates and tiny probes preclude a general transfer claim. Test fixed endpoints separately with generation if feasible.

## Recovery and ordering

First run the copied trajectory to step 64. Persist and retrieve the checkpoint off-machine before acknowledgement. In a fresh process restore and train through 128. Independently run the copied reference from zero through 128 solely for restart verification. Require exact structured equality at 64 and 128, including tensors, optimizer, history, indices and diagnostic arrays. Archive bytes may differ. Publish the pilot separately. A mismatch blocks continuation. Retain the verified restarted branch, not the reference, as the copied starting point for later continuation.

After the gate, run target, random, LoRA, then copied (resume at 128), publishing each before the next. Every 64 updates require a closed bundle below 10 MiB, validated state, off-machine publication, retrieval and byte/digest verification before proceeding. Preserve failures. No pilot retry. Main arms allow at most three transient pre-training transfer retries with exponential backoff starting at 60 s, only after verified release and separate publication. Do not repeat completed updates. One hour per pilot or arm including recovery, release and verification, never past 26 December 2026 15:17 UTC.

## Portable replay

Use the 032 software and environment, `python -m pytest -q tests/test_ms8_{dose,dosecases}.py` with verified WASI assets, and the same blocking off-machine callback contract. On T4 call `scripts.ms8_dose.fit(directory, plan(arm), parent_path, parent_sha, checkpoint=publish)` with a fresh directory and the correct 032 step-64 bundle. For copied pilot use `stop_after=64`, then `resume=restored_path, sha=restored_digest, stop_after=128`; the independent reference uses `stop_after=128` alone. Compare `restore(path, digest, spec)` states and use the verified restarted 128 checkpoint via `resume` and `sha` for the final copied run. Keep bundles private. For independent replication regenerate parents per 032; if archive bytes differ, record and substitute the new `PINS` in a separate reproduction revision before fitting. Do not treat a new parent as verification of the campaign’s exact bundle.
