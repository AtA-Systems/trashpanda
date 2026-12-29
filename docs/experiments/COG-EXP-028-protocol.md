# NF4 block exchanges on AI2 ARC-Challenge

Owner: [COG-EXP-028](../research/record/COG-EXP-028.md)

## Questions and controls

Measure the change from FP16 to 4-bit NF4 for the same three Qwen3-4B configurations already evaluated in [the ARC study](COG-EXP-024-protocol.md). Reuse those complete receipts, not another FP16 run. Then test larger Qwen2.5-14B Base and Instruct models and one block exchange under NF4. These are different training families: larger-model differences are not a pure scale effect, and no 14B FP16 penalty can be measured here. The two 14B donors are not Thinking and Instruct variants of the 4B pair.

## Arms

Run Q4III, Q4TTT, Q4TIT, Q14BBB, Q14III and Q14BIB separately. Q4 and Q14 identify model size, not bit width. For 4B retain the original 9/18/9 split, with I = Instruct and T = Thinking. For 14B use 12/24/12, with B = Base, I = Instruct. The middle donor supplies blocks 12–35 inclusive. The outer donor supplies all other parameters. Pin `Qwen/Qwen2.5-14B` at `97e1e76335b7017d8f67c08a19d103c0504298c9` and `Qwen/Qwen2.5-14B-Instruct` at `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`. Both are Apache-2.0. Use NF4 linear weights for attention and MLP projections with FP16 compute, no double quantization. Retain FP16 embeddings, output head, norms and biases. This is mixed precision, not four bits per model parameter.

## Measures and decision

Use the exact same ARC-Challenge split, raw zero-shot prompt, choice logits, token fingerprint, batch policy, seed 42 and complete-set requirement as the FP16 study. All 1,172 questions, 79,940 unpadded input tokens. Primary contrasts: each 4B NF4 arm minus its FP16 counterpart; each NF4 hybrid minus each of its own NF4 parents. Report accuracy, paired differences and two-sided 95% bootstrap intervals (10,000 draws, seed 42). A hybrid clears the within-family criterion only if both lower bounds exceed zero. The 14B screen is exploratory. Fix BIB in advance because it places the instruction-tuned middle inside the other donor, mirroring the direction of TIT without assuming equivalent donors. Also report descriptive 14B versus FP16 TIT deltas. Published neighbors use the same [fixed reference panel](../research/evidence/COG-EXP-024-evidence.md#published-comparison-panel).

Report peak PyTorch allocated GiB, load time and scoring throughput (questions and unpadded input tokens per second excluding load and preparation, including logging). Peak includes assembly and may differ from steady-state memory; throughput is not decoding speed. Different sessions and software can influence resource comparisons. No claims about 14B FP16 accuracy or speed based on theoretical storage.

## Replay and budget

Use one T4 and the [ARC runtime](COG-EXP-024-protocol.md) with Transformers 4.57.6, Accelerate 1.16.0, bitsandbytes 0.49.2 and PyArrow. Download the pinned outer model through Transformers with NF4 projection loading. For a hybrid, stream only the necessary donor shards and replace all middle parameters, quantizing each replacement projection on the GPU. Verify topology, logical size, projection count, NF4 state, device, FP16 exceptions and finite probe logits. Both 14B tokenizer files have SHA-256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`; the input digest must match the 4B study. Allow 30 minutes per arm including setup, three hours aggregate wall time from first allocation and no extension beyond 26 December 2026 15:17 UTC. Do not start without an arm budget remaining. Preserve any failures without scores.

```sh
python -m scripts.ms8_quant_arc --arm Q4III > Q4III.jsonl
python -m scripts.ms8_quant_arc --score Q4III.jsonl --against reports/cognition/COG-EXP-024-III.jsonl
```

Substitute the other arm names and supply the corresponding receipts after `--against`. Only complete 1,172-item results are eligible. Do not extrapolate these scores to code generation.
