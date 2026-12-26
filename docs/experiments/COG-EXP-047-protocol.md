# Diverse continuation from matched 14B checkpoints

Owner: [COG-EXP-047](../research/record/COG-EXP-047.md)

## Question and comparison

Does replacing three repeated passes with 96 new issues improve transfer at a fixed optimizer cursor? Continue copied first, then additive LoRA. For each branch start with the exact original 64-step state including optimizer moments and history, and train on 192 new prompts once. Compare with the existing [042 repeated trajectory](COG-EXP-042-protocol.md) at step 256, never replaying its updates. The copied parent is the interrupted step-64 state, verified equal to the uninterrupted reference in 042. LoRA starts from the [032 final bundle](COG-EXP-032-protocol.md). Use the exact digests in the [runner](../../scripts/ms8_wide.py). No reselection or new initialization.

This is a comparison of curricula, not pure diversity at identical token cost. Each sees 256 total updates including the same 64 parent updates within method. The new issues change task mix, sequence lengths and token exposure. The original 32 issues contain 4,682 supervised targets per pass. The 96 additional issues have 15,264 supervised targets including EOS versus 14,046 on three repeats. Thus cumulative budgets are 19,946 versus 18,728 targets. Do not infer scaling to much larger datasets.

## Data and procedure

Use original training fixtures [text](../../scripts/ms8_wide_a.py), [numeric](../../scripts/ms8_wide_b.py), [collections](../../scripts/ms8_wide_c.py) and [state](../../scripts/ms8_wide_d.py), in that order. Both leads per issue, plain first, same 032 teacher-forced two-module target format. Shuffle the 192 pairs once with Python Random(42). Ordered JSON SHA-256 `c0fa1783bf29068aa548650608299158469171abe13d83162d36d549e23a4877`. Require all starter, single-module and full-reference controls in `tests/test_ms8_wide.py` before training. Native pinned tokenizer preflight: 242–380 input positions, 58,572 total, no truncation. These fixtures were drafted before the 046 baseline. No 046 data in training, diagnostics or selection; the independently authored evaluation has no exact prompt overlap but related concepts can recur.

Use the same one-T4 deterministic environment, model revision, NF4, FP16 features, FP32 trainables, seed 42 and final block 47 as 042. Reuse all 568,320 trainable values and AdamW state per method (lr 0.0005, weight decay 0.01, clip 1). Compute frozen features for each new example once. No validation-driven stopping. Call `scripts.ms8_wide.fit(directory, plan(arm), parent_path, plan(arm)['parent_sha'], checkpoint=callback)` for `copied` then `lora`. The callback must durably store each step-128/192/256 bundle off-machine and verify exact bytes before acknowledging it. Use `restore` for CPU cursor, plan, shape and optimizer verification. Keep weights private. No mid-training retry. The 032 and 042 restart pilots establish parent recovery, not a new recovery guarantee for this runner.

## Endpoints and boundaries

Verify all 192 additional losses, checkpoint identities, retained parent prefix and exact diagnostic continuity. Primary descriptive endpoint: mean assistant-only reference NLL on the previous 042 validation panel at diverse step 256 minus repeated step 256, averaging both wordings within each issue, reporting signs across twelve issues. Report original training-panel and off-task probe NLL, stock, starting and intermediate diagnostics, resource costs and target exposure. This validation set has already been inspected. It is not a coding score. Reserve both fixed endpoints for a separately registered executable comparison on the 046 panel regardless of diagnostic results.

One hour per arm including downloads, off-machine checks, release and verification, no launch without full headroom before 9:17 AM CST on 26 December 2026. Only transient transfer failures before training permit up to three retries after separate publication, exponential backoff from 60 seconds after release, within the original arm deadline. Stop on any other error or missed gate. No duplicate updates or replacement of failed attempts.
