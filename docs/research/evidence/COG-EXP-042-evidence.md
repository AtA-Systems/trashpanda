# Training duration and initialization evidence

Owner: [COG-EXP-042](../record/COG-EXP-042.md) · [Protocol](../../experiments/COG-EXP-042-protocol.md) · [Report](../../../reports/cognition/COG-EXP-042-report.md)

## Copied recovery pilot — passed

26 December 2026, 03:59:44–04:19:03 UTC. Source `b47835b`, one Tesla T4, seed 42, 1,160.36 s through verification. [Sanitized receipt](../../../reports/cognition/COG-EXP-042-pilot.json) includes environment, plan, actual indices, phase timings, bundle hashes, losses and per-example diagnostics. The copied intervention took only indices from the 032 target checkpoint. Initial weights came from the corresponding dequantized NF4 slices.

All four bundles were below 10 MiB, stored off-machine, retrieved and byte-verified before acknowledgement. Rechecked receipt hashes, source identities and optimizer shapes. The interrupted and independent branches matched exactly at 64 and 128 across twelve tensors per boundary and all structured state, including losses, indices and diagnostics. Independent verification after release reproduced this result. The restarted step-128 archive (`5f3dabfd67295a7baf0c45df5da134e1886ab997a837ee8c360cd8bc10284080`) and uninterrupted archive have different serialization hashes. Only the former may continue. No active assignments remained.
