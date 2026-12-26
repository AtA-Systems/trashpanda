# A trace selection error stopped 30B HumanEval

Owner: [COG-EXP-039](../../docs/research/record/COG-EXP-039.md) · [Protocol](../../docs/experiments/COG-EXP-039-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-039-evidence.md)

**No HumanEval score is available.** The worker checked all 164 inputs, generated one response and stopped during trace validation. The incomplete panel cannot be compared with other models.

The runner selected the last two graph traces expecting one prompt-processing graph and one single-token decoding graph. Both were decoding graphs. Replaying the complete saved trace revealed the earlier prompt graphs and passed the underlying CUDA checks. This identifies a measurement bug, not an out-of-memory error, evidence of CPU fallback or a coding failure. The frozen protocol forbids resuming or rerunning this panel.
