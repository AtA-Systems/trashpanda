# Independent maintenance baseline before expanding the training corpus

Owner: [COG-EXP-046](../research/record/COG-EXP-046.md)

## Question and data

How often does unmodified NF4 Qwen2.5-Coder-14B-Instruct solve a new two-module issue under both wordings? This is a baseline only, not a comparison to existing panels. Freeze the [lifecycle](../../scripts/ms8_holdout_a.py) and [API](../../scripts/ms8_holdout_b.py) fixtures, 12 each, before inference. Separate authors were instructed not to inspect training cases or each other's panels. They are original synthetic issues, not sampled repositories. The same bug classes can recur; independent drafting does not guarantee semantic disjointness. Each starter fails a public check, both single-module substitutions fail the full suite and both reference modules together pass in WASI. Require these tests before inference. Never use these 24 examples in gradient updates, saliency selection or checkpoint selection. Future comparisons must use all 48 identical first requests and reuse this baseline, not regenerate it.

## Execution and replay

Use [043 environment and first-answer procedure](COG-EXP-043-protocol.md), seed 42, stock C14 only, revision `aedcc2d42b622764e023cf882b6652e646b95671`, one T4, no CPU offload, native chat, greedy batches of four, EOS or 1,024 output tokens. The [runner](../../scripts/ms8_holdout.py) substitutes only the panel in `ms8_dosegen`. Present plain then negative for each case in file order, lifecycle before API. Both prompts include the public check and the same detailed requirements. No hidden checks in messages, no revision, sampling or extraction repairs. Run `python -m scripts.ms8_holdout > private.jsonl` then after release run `python -m scripts.ms8_holdout --grade private.jsonl` on the controller using verified 030 WASI assets and Wasmtime 51.0.0. Never execute guest Python natively. Retain only sanitized results upstream. Require 50 stream records, exact order, token fingerprint recorded and two matching isolated grades plus controller replay.

## Outcomes and limits

Primary: count out of 24 passing both public and hidden checks under both wordings. Report per-domain counts, public and full counts per wording, caps, syntax and format errors, hidden regressions, output tokens, time and peak allocation. Inspect the first public-only pass and first paired success in source order if present. No partial score. These fixtures can miss defects. There is no directly comparable published frontier score.

Two hours from first launch including grading and release, ending no later than 9:17 AM Chicago time on 26 December 2026. Only pre-inference transient weight-transfer failures allow up to three retries, exponential backoff from 60 seconds after separate verified publication. Preserve the original deadline and do not repeat completed work.
