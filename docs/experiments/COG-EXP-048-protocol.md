# Repeated copied-channel training on the independent maintenance panel

Owner: [COG-EXP-048](../research/record/COG-EXP-048.md)

## Fixed control and comparison

Evaluate **copied-repeat only**: the [042 copied checkpoint](../../reports/cognition/COG-EXP-042-copied.json) after 256 updates over 32 issues repeated four times, SHA-256 `f25e07f70424bc6e4a3e8736dca16f9c88e0b6fa4ff9ec89a9246451a52e5e91`. No training or checkpoint selection. Compare with the [046 stock receipt](../../reports/cognition/COG-EXP-046-stock.json), SHA-256 `5adc34c4bbc5e886fd94b4248bf646c89cde0aeada92ee2d450dc1a7bf13e93d`; never regenerate stock. Reserve this control unchanged for a separate study comparing copied-wide, lora-repeat and lora-wide, all fixed at step 256 regardless of the observed result. This protocol does not authorize those arms.

## Reproduction

Use the [046 panel and inference procedure](COG-EXP-046-protocol.md) unchanged except for installing the verified copied slices in block 47 via the [curriculum runner](../../scripts/ms8_curriculum.py). One T4, NF4 C14, seed 42, greedy batches of four, cap 1,024, no review. Run `python -m scripts.ms8_curriculum copied-repeat --checkpoint train-256.pt > private.jsonl` from the repository root with the pinned 042 receipt. After release, run `python -m scripts.ms8_curriculum copied-repeat --grade private.jsonl` with Wasmtime 51.0.0 and verified 030 WASI assets. No native execution of generated code. Require all 50 records, two equal isolated grades, separate controller replay and identical 046 token fingerprint `6036f01bc268ba563335fbb3718d27b82faac72d2c3e5151f4dad04e5384c73b`. Publish only sanitized receipts. Do not score incomplete panels.

## Endpoints and limits

Primary: issues passing full checks both ways out of 24 and paired wins/losses/ties against stock at issue level. Also report both-way counts per domain, public and full passes by wording, public passes with hidden failures, caps, syntax and format errors, generation seconds, tokens and peak allocation. Inspect the first paired gain and loss in fixture order where available, otherwise the first public-only success. Known stock results, synthetic tasks, recurring concepts and incomplete hidden suites limit generalization. No direct frontier comparison.

Budget 90 minutes from first launch including release and replay, entirely before 9:17 AM CST on 26 December 2026. Only transient weight-transfer failures before inference allow up to three retries within the same deadline, after verified publication and exponential backoff starting at 60 seconds after publication. Stop on any other failure. No extension or rerun.
