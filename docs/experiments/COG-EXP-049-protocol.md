# Diverse LoRA first answers on independent engineering issues

Owner: [COG-EXP-049](../research/record/COG-EXP-049.md)

## Question and endpoint

Does the [047 diverse LoRA](../../reports/cognition/COG-EXP-047-lora.json) checkpoint solve more issues under both wordings than [046 stock](../../reports/cognition/COG-EXP-046-stock.json)? Use only `lora-wide`, step 256, SHA-256 `17a65f711a122605e01504b4ebc6041fd52b6828551a8f109be93ce19f48413a`. No new training, selection or stock generation. This checkpoint was fixed before the repeated copied control. Preserve the result for separate comparisons with repeated LoRA and diverse copied channels, regardless of score. Stock alone cannot isolate curriculum effects.

## Procedure and limits

Use the [048 execution procedure](COG-EXP-048-protocol.md) with only the intervention changed: one T4, NF4 C14, seed 42, greedy batches of four, cap 1,024, no revision. Same 24 issues in order, plain then negative with public example. Run `python -m scripts.ms8_curriculum lora-wide --checkpoint train-256.pt > private.jsonl` from the repository root. After release run `python -m scripts.ms8_curriculum lora-wide --grade private.jsonl` with Wasmtime 51.0.0 and verified 030 WASI assets. Never execute generated code natively. Require 50 records, exact stock token fingerprint and prompt identities, two equal grades and independent replay. No partial scores. Publish only sanitized receipts.

One hour from first allocation including release and replay, entirely before 9:17 AM CST on 26 December 2026. Reserve 800 seconds after generation for release and scoring. Recent stock and repeated copied runs took about 24 and 30 minutes through grading. Only transient weight-transfer failures before inference permit up to three retries after separate verified publication, exponential backoff from 60 seconds after publication, within the original deadline. Otherwise stop. No rerun or extension.

## Reporting

Report full passes under both wordings out of 24 and paired wins/losses/ties versus stock using `python -m scripts.ms8_curriculum_pairs lora-wide stock`. Exact two-sided discordance probability is descriptive. Also report counts by domain, public and full by wording, hidden regressions, caps, syntax and format errors, tokens, generation seconds and peak allocation. Inspect first paired gain and loss in issue order when present, otherwise first public-only success. Synthetic issues and limited checks do not establish repository or frontier parity.
