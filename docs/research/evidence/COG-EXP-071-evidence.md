# D physical comparison and checkpoint verification

Owner: [COG-EXP-071](../record/COG-EXP-071.md)

[Protocol](../../experiments/COG-EXP-071-protocol.md) · [Receipt](../../../reports/cognition/COG-EXP-071-d.json) · [Report](../../../reports/cognition/COG-EXP-071-report.md)

Source `f63c09f028bc7569ab5fa446376e149dca79178c`. All 55 source/input hashes matched. Single attempt after idle, storage and ledger checks. Stock, initialized, hooked and first backward losses agreed. All 26 boundaries passed frozen identity checks, four-part durable recovery and exact optimizer reload. All 104 parts (97,181,192 bytes) were recovered off machine before acknowledgment. No interrupted run or checkpoint selection.

After release, verified storage identities, part hashes, state fingerprints and loss history prefixes. The portable verifier reproduced the result mapping. Public JSON SHA-256: `e11ed3f8cfd6448dd7e453015f49af8afbdc1f55de343690f1cde03a3ee2462d`. Terminal state: `c5d538023a049627a13a7e6f1e6cf1dd6ec3118390cb03d4e651e4890d8bb86e`. Selected FP32 SHA-256: `c06f7ef3f17eb37697aef538c9433a38cd74f3d24fecf4aff553093902881ffc`.

Reconstructed B and D index vectors matched exactly. Gathered original selected values from the pinned BF16 source in projection order, cast to FP32 and verified the original digest. Receipt field `changed` counts 273,802 nonzeros; direct comparison found 273,801 differences. Layer 4 down projection flat index 2,213,346 was −0.0017317462479695678 at step 25,600 and exactly the stock −0.0021209716796875 at step 26,614.

Release preceded the deadline. Separate queries confirmed no active sessions, zero assignments and zero usage rate.
