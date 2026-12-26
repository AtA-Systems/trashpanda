# Training duration and initialization evidence

Owner: [COG-EXP-042](../record/COG-EXP-042.md) · [Protocol](../../experiments/COG-EXP-042-protocol.md) · [Report](../../../reports/cognition/COG-EXP-042-report.md)

## Copied recovery pilot — passed

26 December 2026, 03:59:44–04:19:03 UTC. Source `b47835b`, one Tesla T4, seed 42, 1,160.36 s through verification. [Sanitized receipt](../../../reports/cognition/COG-EXP-042-pilot.json) includes environment, plan, actual indices, phase timings, bundle hashes, losses and per-example diagnostics. The copied intervention took only indices from the 032 target checkpoint. Initial weights came from the corresponding dequantized NF4 slices.

All four bundles were below 10 MiB, stored off-machine, retrieved and byte-verified before acknowledgement. Rechecked receipt hashes, source identities and optimizer shapes. The interrupted and independent branches matched exactly at 64 and 128 across twelve tensors per boundary and all structured state, including losses, indices and diagnostics. Independent verification after release reproduced this result. The restarted step-128 archive (`5f3dabfd67295a7baf0c45df5da134e1886ab997a837ee8c360cd8bc10284080`) and uninterrupted archive have different serialization hashes. Only the former may continue. No active assignments remained.

## Targeted replacement — complete

26 December 2026, 04:21:43–04:32:41 UTC. Source `ef73d5f`, one Tesla T4, seed 42. Worker 618.35 s, peak allocation 10.20 GiB, 660.16 s through verification. [Target receipt](../../../reports/cognition/COG-EXP-042-target.json) includes the step-64 parent digest, plan, all 512 losses and seven new bundle digests. Verified the restored parent history and indices, every 64-step checkpoint from 128 through 512, optimizer state, diagnostic continuity and worker log hashes. The stock arrays and channel indices matched the copied pilot exactly. Step-512 SHA-256 `1b53aefcfc0c73e8e5ead74cb0f14cd09e5d0b4ead6f2753a425ff19ea8adbae`. No retry. Release confirmed; independent post-release verification passed.

## Random replacement — complete

26 December 2026, 04:38:02–04:48:03 UTC. Source `5ee0333`, one Tesla T4, seed 42. Worker 559.82 s, peak 10.20 GiB, 603.03 s through verification. [Random receipt](../../../reports/cognition/COG-EXP-042-random.json) includes all losses, diagnostics and seven new bundle digests. Verified parent identity, indices, history prefix, each optimizer state, checkpoint continuity and logged hashes. Stock diagnostic arrays matched target exactly; no selected indices overlapped. Final SHA-256 `bb4ea2e0c79cbcd4f769dc2e901c4fa917941a5fb8f17644ae8dd5fa3df36f50`. No retry. Release confirmed, independent post-release verification passed.

## LoRA attempt 1 — training stream refused

26 December 2026, 04:49:08–04:49:45 UTC, source `956b2e0`, one Tesla T4. Setup returned the hardware inventory. The next connection, intended to start training and carry checkpoint frames, was refused with `Already-active SSH session (HTTP 429)`. That refusal was the entire training log (SHA-256 `fb406d1205c24045a35b9b0dd6ec85ab5283b693facdd983f2d1d8143d79d5a8`). No worker header, deployment, update or checkpoint was recorded. The controller’s missing-frame error followed from the refused connection. No forced connection was attempted. Confirmed termination, zero active assignments and no remaining sessions. Revalidated the original step-64 LoRA bundle and optimizer on the controller. Only a fresh, backed-off pre-training transfer is eligible, under the unchanged 05:49:08 UTC deadline. The exact cause of the occupied connection is unknown.

## LoRA attempt 2 — complete

26 December 2026, 04:58:23–05:09:13 UTC. Source `aa2902c`, one fresh Tesla T4, seed 42, worker 609.96 s, peak 10.20 GiB, 652.60 s through verification for this attempt. More than eight minutes elapsed after release before recovery. Verified identical original deadline, plan, worker, protocol and training source hashes. The controller rechecked the step-64 parent locally between setup and opening the new stream. No forced connection or repeated updates. The [LoRA receipt](../../../reports/cognition/COG-EXP-042-lora.json) includes all losses, diagnostics and seven new bundle digests. Verified restored history, optimizer states and checkpoint continuity. No masked indices; stock arrays matched target exactly. Step-512 SHA-256 `6e8777b1bd34a78476f40680be844c7548895b9f5bd65b7d740267ff01587ea0`. Release confirmed; independent verification passed.

## Copied continuation attempt 1 — interrupted model transfer

26 December 2026, 05:18:06–05:22:32 UTC. Source `205398b`, one Tesla T4, seed 42. The worker identified the verified pilot restart at step 128. A pretrained-weight transfer failed with `requests.exceptions.ChunkedEncodingError` after 3,794,508,389 bytes with 1,160,338,955 still expected. No deployment, optimizer update or new checkpoint. Worker elapsed 222.10 s and reported zero peak allocated bytes. The missing controller frame was a consequence. Private training log SHA-256 `9d89505870cae37ec9322d22dcff002da734b47c5ce57c874179c8b9ce41d7fc`. Confirmed termination and no active assignments. Independently restored the prior step-128 checkpoint on the controller and verified its digest, plan, optimizer and 128 loss entries. Recovery must retain the original 06:18:06 UTC deadline.

## Copied continuation attempt 2 — interrupted model transfer

26 December 2026, 05:28:00–05:36:30 UTC. Source `d57e22e`, one fresh Tesla T4, seed 42. Verified the original deadline, plan, protocol and worker and training source hashes. After more than five minutes of backoff, a second transfer ended with `requests.exceptions.ChunkedEncodingError`: 3,584,424,954 bytes read, 1,401,786,326 more expected. Worker elapsed 467.43 s, peak allocated bytes zero. The missing frame followed the download exception. No deployment, new update or new checkpoint. Private training log SHA-256 `13356bff9ff9d36e99621be4ae180cec234f78950cc7717370b24bbdb03996d3`. Verified release, zero active assignments and the complete step-128 state again. The next eligible attempt requires at least 120 seconds after release and retains the 06:18:06 UTC deadline.

## Copied continuation attempt 3 — complete

26 December 2026, 05:38:46–05:49:52 UTC. Source `c24ee1b`, one fresh Tesla T4, seed 42, more than 120 seconds after the previous release. Verified unchanged original deadline, plan, worker, sources and protocol. Worker 622.40 s, peak 10.20 GiB, 668.42 s through verification for this attempt. The [copied receipt](../../../reports/cognition/COG-EXP-042-copied.json) preserves the pilot’s restarted 128-step history, indices and all earlier diagnostic arrays exactly. Verified the six new checkpoints from 192 through 512, optimizer states, source identity and log hashes. Final SHA-256 `ce42499efe63fcdaade838e312f940f69f9874c3177328a9c39ed6ae5769e6c6`. Release confirmed; independent verification passed.
