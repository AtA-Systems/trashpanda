# One full Python training pass on a single T4

Owner: [COG-EXP-056](../../docs/research/record/COG-EXP-056.md)

[Protocol](../../docs/experiments/COG-EXP-056-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-056-evidence.md) · [Checkpoint measurements](COG-EXP-056-refined.json)

Qwen2.5-Coder-0.5B-Instruct completed 26,614 updates on distinct examples, with 4,817,883 supervised tokens including EOS. At the final step **all 2,903,040 selected values differed from stock** across 66 projection slices in 22 layers. The other 491,129,728 parameter values matched stock. This verifies that the direct edits stayed within the fixed selection throughout the sampled checkpoints.

| Training diagnostic | Result |
|---|---:|
| First 1,024 examples, mean assistant loss | 0.31514 |
| Final 1,014 examples, mean assistant loss | 0.26181 |
| All examples, equal weight per example | 0.27612 |
| Update time | 11,782.99 s |
| Worker time including checkpoint handling | 12,751.56 s |
| Controller start through release | 12,800.22 s |
| Peak PyTorch allocation | 4.98 GiB |

Update time corresponds to 2.26 examples or 409 supervised tokens per second, excluding checkpoint handling. Peak allocation excludes reserved memory and other device use.

The blocks contain different tasks. Lower late training loss does not establish convergence, generalization or better repairs. The 1,425 development items were not used. Relative to experiment 055, task mix, learning rate and duration all changed. This one-seed run tests feasibility, not whether targeting beats other selections. Only the final checkpoint is eligible for the requested comparison.
