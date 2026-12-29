# Original HumanEval on the 30B coder

Owner: [COG-EXP-039](../research/record/COG-EXP-039.md)

## Question and comparison

How many original Python HumanEval functions does the stock IQ3_XXS Qwen3-Coder-30B-A3B-Instruct deployment solve on one T4? Use all 164 [original tasks, user instructions, extraction, WASI checks and published context](COG-EXP-029-protocol.md). Compare paired passes against the earlier C7, III and TIT receipts using 10,000 task bootstrap samples, seed 42. Report caps, verdict counts, first numeric discordance each way against C7, strict published neighbors, speed and sampled device peak. Treat this as a deployment comparison, not a causal size or precision effect: tokenizer, model, backend, direct framing, batch size and memory measurement differ. Not HumanEval+, not a repository test. Public training overlap is possible.

## Frozen run

Keep the [three-task pilot’s](COG-EXP-038-protocol.md) pinned model, runtime, single unprivileged server, 2,048-token context, uncached direct input and T4 checks. No pilot requests. One sequence at a time in numeric order, greedy seed 42, EOS or 768 generated tokens. No repair, resume, reruns or partial scores. Two hours total including setup, release and grading, never after 26 December 2026 15:17 UTC. Completion socket timeout 3,600 seconds. Server file size limit 512 MiB; reject clipped logs. Check loader placement, all observed CUDA scheduler assignments and detailed final prefill and decode graphs for the first request (earlier microbatches may omit logits). Require sampling coverage on the first request; report aggregate sampled peak, not physical residency. Stop on mismatch or failed validation.

## Replay

Use `scripts.ms8_gguf_he.prepare(tokenizer_json, new_panel)` on the controller with the [reference tokenizer](COG-EXP-037-protocol.md) and tokenizers 0.22.2. The private panel contains only IDs, user text and token sequences: 27,176 tokens, range 68–422, SHA-256 `e2d3fa69b98df49b682c45cd9218f8b04ecd30649b3be8172041d9567af6aa57`. Transfer it privately with mode 0600. Check every GGUF token sequence before generation. With the four `scripts/ms8_gguf*.py` files run:

```sh
python3 -I scripts/ms8_gguf_he.py --panel panel.json --sha256 e2d3fa69b98df49b682c45cd9218f8b04ecd30649b3be8172041d9567af6aa57 --run runs/private-he
```

Each response is saved exclusively and hashed. Keep the directory private. On the separate controller call `scripts.ms8_gguf_he.score(run_dir, tokenizer_json, assets)` twice with Wasmtime 51.0.0 and verified WASI assets. Check identical verdicts, hashes, order and completeness before reporting. Publish only sanitized outcomes, digests, timing and placement evidence. Never execute candidates natively.
