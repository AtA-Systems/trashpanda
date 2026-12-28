# C training verification

Owner: [COG-EXP-069](../record/COG-EXP-069.md)

[Protocol](../../experiments/COG-EXP-069-protocol.md) · [Training receipt](../../../reports/cognition/COG-EXP-069-c.json) · [Report](../../../reports/cognition/COG-EXP-069-report.md)

Registration `b7af6eb0207d6bbea38f875228cd1318a539febf`. All 55 source/input hashes matched. One attempt after idle, storage and allocation checks. Stock, initialized, hooked and first backward losses agreed. All 26 boundaries passed frozen-parameter audits and exact optimizer reload. All 104 parts (97,181,192 bytes) were recovered from off-machine storage before acknowledgment. No interruption or checkpoint choice.

After release the offline audit verified storage identities, part digests, optimizer fingerprints and loss history prefixes. The portable verifier reproduced the result mapping. Public JSON SHA-256: `01358d1836396fc35b6786173669e05139a74ffa194f29eb6ab45259720491c9`.

Terminal state: `074e53bb524dd5d6c75e926a7927bb6fabfdb7df5f9a329859162d9307cc5223`. Selected FP32 SHA-256: `f236c314ae59005f9d6e815b2ee9e942cb9a854cd45620f07ed6fbf3b48a016e`. The receipt’s changed counts measure nonzeros. Separately gathered the original 72 projection slices in mask order from the pinned BF16 source, cast to FP32 and checked the original digest. Elementwise comparison against recovered terminal values found 273,802 differences.

Release preceded the deadline. Separate session and usage queries confirmed no active sessions or assignments and zero usage rate.
