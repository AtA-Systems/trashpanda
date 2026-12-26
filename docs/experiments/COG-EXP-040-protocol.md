# First-answer maintenance on a low-bit 30B coder

Owner: [COG-EXP-040](../research/record/COG-EXP-040.md)

## Question and comparison

Does stock Qwen3-Coder-30B-A3B-Instruct IQ3_XXS solve more two-module issues under both wordings on the first answer than [stock C14](COG-EXP-031-protocol.md)? Use only the 12 previously inspected [original maintenance issues](COG-EXP-030-protocol.md), both wordings, same order and user text, two-module parser, public and combined tests. No repair. Compare against the published C14 **first** fields only. Primary outcome: count passing the full suite under both wordings; report issue-level wins, losses and ties. Include public and full counts by wording, hidden failures, caps, format errors, first source-order discordance in each direction and first public pass failing hidden checks if available, plain first. Treat this as an exploratory deployment comparison, not an isolated size effect: backend, quantization, framing, batching and model differ. The panel is not fresh or a standard public leaderboard.

## Execution

Retain the [30B deployment](COG-EXP-038-protocol.md), direct ChatML framing and 2,048-token context. Use a new server, one T4, seed 42, greedy, sequential uncached requests, 1,024 generated tokens maximum per answer. Verify all 24 token sequences against the [pinned reference](COG-EXP-037-protocol.md) before generation. Use only the `030/031` panel, SHA-256 `8afcfb6cc6f8c5a7bc7e87d97704df7e3ccefdd004c4c64b020d4f51b8e792db`. Require the full first-request scheduler trace, not just the last two graphs, following the [trace-selection failure](../research/evidence/COG-EXP-039-evidence.md). Check all observed CUDA assignments, startup placement, first request memory sampling and sampled peak. No claim of physical residency. Server file limit 512 MiB, completion socket timeout 4,800 seconds, two hours total including release and scoring, never past 26 December 2026 15:17 UTC. No rerun, repair, resume or partial score.

## Replay

With tokenizers 0.22.2, call `scripts.ms8_gguf_maintenance.prepare(tokenizer_json, new_panel)` on the controller. Transfer the private mode-0600 panel and five `scripts/ms8_gguf*.py` files to an unprivileged Linux T4 worker. Run:

```sh
python3 -I scripts/ms8_gguf_maintenance.py --panel panel.json --sha256 8afcfb6cc6f8c5a7bc7e87d97704df7e3ccefdd004c4c64b020d4f51b8e792db --run runs/private-maintenance
```

Keep responses and logs private. After release call `scripts.ms8_gguf_maintenance.score(run_dir, tokenizer_json)` twice on the separate controller using Wasmtime 51.0.0 with the original verified WASI assets. Never execute candidate code natively. Verify matching grades, hashes and request order. Publish only sanitized receipts and diagnostics. No 033 panel inference in this study.
