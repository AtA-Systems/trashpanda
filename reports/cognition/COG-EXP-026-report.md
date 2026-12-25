# Held-out arithmetic generation in two language shells

Owner: [COG-EXP-026](../../docs/research/record/COG-EXP-026.md)

**The unadapted Instruct control reached the 160-token limit on every question.** None of its answers contained a parseable final residue. This measures failure to deliver an answer under the registered conditions, not 256 observed arithmetic mistakes. The prompt asks for intermediate residues but does not specify the `Final:` line required by the scorer. The training targets demonstrate that format. Any adapter gain could therefore reflect shorter or more consistently formatted answers rather than improved calculation.

## Results

Each arm uses the same 256 unseen synthetic prompts. Invalid answers count as incorrect. Exact traces match the complete worked answer after trimming. Invalid and capped counts can overlap. No published comparison panel exists for this generator.

| Arm | Correct | Invalid | Capped | Exact traces |
| --- | --- | --- | --- | --- |
| III | 0/256 (0.00%) | 256 | 256 | 0 |

## Execution

One Tesla T4 per arm, 25 December 2026 UTC. Times exclude environment setup. Peak allocation is measured by PyTorch.

| Arm | Window | Parameters | Load (s) | Inference (s) | Peak bytes | Restarts |
| --- | --- | --- | --- | --- | --- | --- |
| III | 13:19–13:30 | 4,022,468,096 | 117.83 | 461.72 | 8,451,817,472 | 0 |

[Protocol](../../docs/experiments/COG-EXP-026-protocol.md) · [Receipts](../../docs/research/evidence/COG-EXP-026-evidence.md)
