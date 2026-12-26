# Held-out arithmetic generation in two language shells

Owner: [COG-EXP-026](../../docs/research/record/COG-EXP-026.md)

**The adapter did not meet the registered transfer criterion.** It yielded 256 parseable answers in Instruct but only 16 in the hybrid. Suffix A denotes the same trained update in both models.

**Both unadapted models reached the 160-token limit on every question.** Neither Instruct (III) nor the hybrid (TIT) produced a parseable final residue. This measures failure to deliver an answer under the registered conditions, not 256 observed arithmetic mistakes. The prompt asks for intermediate residues but does not specify the `Final:` line required by the scorer. The training targets demonstrate that format. Any adapter gain could therefore reflect shorter or more consistently formatted answers rather than improved calculation.

## Results

Each arm uses the same 256 unseen synthetic prompts. Invalid answers count as incorrect. Exact traces match the complete worked answer after trimming. Invalid and capped counts can overlap. No published comparison panel exists for this generator.

| Arm | Correct | Invalid | Capped | Exact traces |
| --- | --- | --- | --- | --- |
| III | 0/256 (0.00%) | 256 | 256 | 0 |
| IIIA | 18/256 (7.03%) | 0 | 0 | 2 |
| TIT | 0/256 (0.00%) | 256 | 256 | 0 |
| TITA | 2/256 (0.78%) | 240 | 241 | 0 |

## Paired comparisons

IIIA beat III on 18 questions, lost on none and tied on 238. The gain was 7.03 percentage points (paired 95% interval +3.91 to +10.16). All 256 adapted responses were parseable and finished before the limit, but only two matched the complete worked solution exactly. For descriptive context, guessing uniformly among residues for each question’s modulus would yield 14.07 correct in expectation (sum of reciprocal moduli). This is not a registered comparison or evidence of above-chance computation.

TITA beat TIT on 2 questions, lost on none and tied on 254. The difference was +0.78 percentage points (paired 95% interval 0.00 to +1.95). Its lower bound was not strictly positive. This does not establish that the effects differ between shells.

## Execution

One Tesla T4 per arm, 25 December 2026 UTC. Times exclude environment setup. Peak allocation is measured by PyTorch.

| Arm | Window | Parameters | Load (s) | Inference (s) | Peak bytes | Restarts |
| --- | --- | --- | --- | --- | --- | --- |
| III | 13:19–13:30 | 4,022,468,096 | 117.83 | 461.72 | 8,451,817,472 | 0 |
| IIIA | 13:37–13:43 | 4,022,836,736 | 131.95 | 175.91 | 8,311,536,640 | 0 |
| TIT | 13:47–14:00 | 4,022,468,096 | 228.77 | 482.00 | 8,451,817,472 | 0 |
| TITA | 14:07–14:19 | 4,022,836,736 | 192.50 | 486.14 | 8,453,292,032 | 0 |

[Protocol](../../docs/experiments/COG-EXP-026-protocol.md) · [Receipts](../../docs/research/evidence/COG-EXP-026-evidence.md)
