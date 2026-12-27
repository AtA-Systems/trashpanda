# Interrupted search boundary audit

Owner: [COG-EXP-060](../record/COG-EXP-060.md)

[Protocol](../../experiments/COG-EXP-060-protocol.md) · [Report](../../../reports/cognition/COG-EXP-060-report.md) · [Boundary receipts](../../../reports/cognition/COG-EXP-060-boundaries.json)

Source `21ff1fd`. All 54 source/input digests and the [058](COG-EXP-058-evidence.md) reference pins matched. Noninteractive storage probe passed. A deliberate interrupt during generation triggered the controller's deadline-or-interrupt handler, not budget exhaustion. Cleanup and independent checks confirmed no session, zero assignments and zero usage rate. No retry.

The prescribed final verifier refused the missing result.json. Do not reconstruct it from logs. Instead audit completed boundaries only: for each round 1–16 match the four stored blobs by study, generation, ordinal and recovered SHA-256. Apply [unpack](../../../scripts/ms8_search59.py) to the ordered blobs and hash ascending little-endian int64 indices. Check prior inclusion, logged count and exact growth by the screened proposal on acceptance or zero growth on rollback. All 64 parts matched; rounds 15 and 16 were byte-identical. The published boundary summary SHA-256 is `7b95e3be6a14b352533179b39526ca05b2a5b30a870fa4513139a2200d53e0d0`. Private checkpoint bytes, controller receipts and traces are not distributed. Public digests permit comparison, not recovery. Trial counts and acceptance are worker log observations, not a substitute for final verification.
