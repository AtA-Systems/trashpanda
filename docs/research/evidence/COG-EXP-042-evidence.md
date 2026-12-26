# Training duration and initialization evidence

Owner: [COG-EXP-042](../record/COG-EXP-042.md) · [Protocol](../../experiments/COG-EXP-042-protocol.md) · [Report](../../../reports/cognition/COG-EXP-042-report.md)

## Copied recovery pilot — passed

26 December 2026, 03:59:44–04:19:03 UTC. Source `b47835b`, one Tesla T4, seed 42, 1,160.36 s through verification. [Sanitized receipt](../../../reports/cognition/COG-EXP-042-pilot.json) includes environment, plan, actual indices, phase timings, bundle hashes, losses and per-example diagnostics. The copied intervention took only indices from the 032 target checkpoint. Initial weights came from the corresponding dequantized NF4 slices.

All four bundles were below 10 MiB, stored off-machine, retrieved and byte-verified before acknowledgement. Rechecked receipt hashes, source identities and optimizer shapes. The interrupted and independent branches matched exactly at 64 and 128 across twelve tensors per boundary and all structured state, including losses, indices and diagnostics. Independent verification after release reproduced this result. The restarted step-128 archive (`5f3dabfd67295a7baf0c45df5da134e1886ab997a837ee8c360cd8bc10284080`) and uninterrupted archive have different serialization hashes. Only the former may continue. No active assignments remained.

## Targeted replacement — complete

26 December 2026, 04:21:43–04:32:41 UTC. Source `ef73d5f`, one Tesla T4, seed 42. Worker 618.35 s, peak allocation 10.20 GiB, 660.16 s through verification. [Target receipt](../../../reports/cognition/COG-EXP-042-target.json) includes the step-64 parent digest, plan, all 512 losses and seven new bundle digests. Verified the restored parent history and indices, every 64-step checkpoint from 128 through 512, optimizer state, diagnostic continuity and worker log hashes. The stock arrays and channel indices matched the copied pilot exactly. Step-512 SHA-256 `1b53aefcfc0c73e8e5ead74cb0f14cd09e5d0b4ead6f2753a425ff19ea8adbae`. No retry. Release confirmed; independent post-release verification passed.

## Random replacement — complete

26 December 2026, 04:38:02–04:48:03 UTC. Source `5ee0333`, one Tesla T4, seed 42. Worker 559.82 s, peak 10.20 GiB, 603.03 s through verification. [Random receipt](../../../reports/cognition/COG-EXP-042-random.json) includes all losses, diagnostics and seven new bundle digests. Verified parent identity, indices, history prefix, each optimizer state, checkpoint continuity and logged hashes. Stock diagnostic arrays matched target exactly; no selected indices overlapped. Final SHA-256 `bb4ea2e0c79cbcd4f769dc2e901c4fa917941a5fb8f17644ae8dd5fa3df36f50`. No retry. Release confirmed, independent post-release verification passed.
