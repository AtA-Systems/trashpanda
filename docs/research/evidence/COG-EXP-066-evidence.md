# Random-zero recovery audit

Owner: [COG-EXP-066](../record/COG-EXP-066.md)

[Protocol](../../experiments/COG-EXP-066-protocol.md) · [Report](../../../reports/cognition/COG-EXP-066-report.md) · [Receipt](../../../reports/cognition/COG-EXP-066-b.json)

Source `bffb3dd`, one allocation after storage probe. Verified all 55 source and input hashes. All 26 boundaries and 104 private recovery shards (97,187,848 bytes) passed storage and post-release checks, including generation and component identities, history prefixes and optimizer fingerprints. The portable verifier reproduced the result mapping. Independently verified no session or active assignment.

- Receipt SHA-256: `b64cd76fabe54eba09fa1f6354b2289a55bdee5e9b80626625357eecf093e342`.
- Step 26,614 state: `5a96fd2b320d05f32c81babc6a08b8774fb4c324fbc09e415252aa01fc394341`.
- Selected FP32 bytes: `a81a8e2a18843db05295b0c85844919a837c0ff13ea38813c8abc3422a93720e`.

Exact restoration requires retained private checkpoint and reference mask parts.
