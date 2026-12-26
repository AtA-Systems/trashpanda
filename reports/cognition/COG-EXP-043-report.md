# First-answer maintenance after one and eight training passes

Owner: [COG-EXP-043](../../docs/research/record/COG-EXP-043.md) · [Protocol](../../docs/experiments/COG-EXP-043-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-043-evidence.md)

## Stock attempt 1 — unscored

A pretrained weight download ended 320,922,305 bytes short. The T4 was released before any generation. This is a transfer failure, not a failed coding task.

## Stock 14B baseline: one issue passed under both wordings

The unmodified NF4 Qwen2.5-Coder-14B-Instruct passed public checks on **4/12 plain and 3/12 negative** prompts. Full checks reduced these to **3/12 and 2/12**. Only `sheet-range` passed both ways. The plain wording also succeeded on `log-runs` and `tile-recency`; the negative wording also succeeded on `dial-prefix`. These are paired prompts, not 24 independent issues. There was no repair round.

On negative `carton-digit`, the model correctly weighted digits from the right and compared the check digit separately. But it used Python’s `isdigit()` without an ASCII check. It therefore accepted a payload containing Arabic-Indic zero followed by an ASCII zero check digit. Passing the public example concealed a validation error despite the instruction not to accept malformed codes. This example does not establish a general wording effect.
