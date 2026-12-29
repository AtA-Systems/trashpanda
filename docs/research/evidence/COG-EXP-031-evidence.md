# Larger maintenance deployment evidence

Owner: [COG-EXP-031](../record/COG-EXP-031.md) · [Protocol](../../experiments/COG-EXP-031-protocol.md)

## C14 attempt 1 — interrupted weight transfer

25 December 2026, 19:04:04–19:08:16 UTC, source `40893bd23dd8edc2c8a748e63ead1178893e8e54`. One Tesla T4, stock pinned Coder Instruct 14B, seed 42 requested. In `ms8_nf4.assemble_nf4`, `from_pretrained` failed during the Hugging Face Hub HTTP download, before a deployment header or generation. The worker was alive with 26,037 MiB in the model cache at 19:07:58 UTC. The terminal error, not idle GPU utilization during download, established failure:

```text
requests.exceptions.ChunkedEncodingError: ('Connection broken: IncompleteRead(4559139761 bytes read, 395707583 more expected)', IncompleteRead(4559139761 bytes read, 395707583 more expected))
```

Controller exit 1. Termination confirmed with zero assignments and an independent empty session listing. Verified empty output (0 bytes, SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`) and private stderr SHA-256 `629ee983010282d5268f25264d44f43ad373b0ac6ac94e2b4923bdf2e21435b3`. No checkpoint, predictions or score. A fresh transfer is eligible after backoff without changing the arm deadline of 20:34:04 UTC.

## C14 attempt 2 — complete

25 December 2026, 19:09:22–19:23:16 UTC, source `c51c5a6`, seed 42. Fresh T4 after 66 seconds of backoff, within the original budget. Controller exit 0, zero assignments after release. All 24 requests and ten repairs checked against private hashes and token counts. Independent WASI regrading reproduced the sanitized file byte for byte; the published recount matched the original score.

- [Receipt](../../../reports/cognition/COG-EXP-031-C14.jsonl) SHA-256 `8933c519c2d81f4a4096ca9809ab973666017afab4da7a2b35fdfc6a190236f0`.
- [Deployment](../../../reports/cognition/COG-EXP-031-C14-deployment.json) SHA-256 `f27e891159405070cccfafff604fe2285f3b904c2c14d0a83267718c5edd39d8`.
- Private transcript SHA-256 `690389e678520db9480e95c71c3d890699b6c810eec8022465a785120216a8f9`.

## I14 attempt 1 — complete

25 December 2026, 19:28:11–19:48:14 UTC, source `6fd0fd6`, seed 42. One T4, no restart, exit 0 and no assignments after release. Initial token fingerprint matched C14. Verified all 24 requests and 17 repair digests, lengths and stop flags; independent WASI grading and receipt recount matched byte for byte.

- [Receipt](../../../reports/cognition/COG-EXP-031-I14.jsonl) SHA-256 `fd3081eb3c2c253af0bc843395f9533cde2117477135ae4c9e2b5dbc55cc0616`.
- [Deployment](../../../reports/cognition/COG-EXP-031-I14-deployment.json) SHA-256 `9b61c46e9ef279e83da3fa4928f9e613b1aa0575d31e3aa501567969c7645b46`.
- Private transcript SHA-256 `61625faaf5de0f79318373da31b5551404082e558d99e0c82b5ac291b799927c`.

## ICI attempt 1 — complete

25 December 2026, 19:49:17–20:28:56 UTC, source `fc3e0b2`, seed 42. One T4, no restart, exit 0 and no assignments after release. Initial token fingerprint matched both parents. Verified all 24 requests and 21 repairs against the private transcript. Independent WASI regrading and receipt recount matched byte for byte.

- [Receipt](../../../reports/cognition/COG-EXP-031-ICI.jsonl) SHA-256 `6ae8a2aea1bfb0ad22c3b541f8c0c18a11202771944ddc7c36a3b7261c4c9a8b`.
- [Deployment](../../../reports/cognition/COG-EXP-031-ICI-deployment.json) SHA-256 `55eaddb1a900d44552ea049c447b3594a8a27cbb77d230580236f4f55dcd3a76`.
- Private transcript SHA-256 `4d18a73219903f5aded9b3a8982a5266455e7f324a61e658d4674db6d7750184`.

Exploratory checks on the first plain locale-cache modules in separate fresh WASI guests, not part of the frozen suite: read `('fr','a')` prefilled with `None` using a loader returning `'new'`, expecting `None` (ICI assertion, C14 pass); read the same key on an empty cache with a loader raising `ValueError('fault')`, requiring a `ValueError` (ICI runtime, C14 pass).

## SVD attempt 1 — complete

25 December 2026, 20:38:29–21:32:28 UTC, source `1fad505`, seed 42. One T4, no restart, exit 0 and no assignments after release. Initial token fingerprint matched all three alternatives. All 24 first responses and 24 repairs checked against private hashes, lengths and stop flags. Independent WASI grading and recount were byte-identical. All 24 targeted layers had measured pre-quantization relative errors within 0.000001 of the square root of discarded energy.

- [Receipt](../../../reports/cognition/COG-EXP-031-SVD.jsonl) SHA-256 `fa55d3dadca6203ce3546a5f5ca0be6198a39205294c22dc537fca3ba3a5cff6`.
- [Deployment](../../../reports/cognition/COG-EXP-031-SVD-deployment.json) SHA-256 `d7c20e5017aeee3ef8cee729f0f5ea8d7e7e295c3fdadd3ad7f5ac6993f17739`.
- Private transcript SHA-256 `51bbee449dbf0d8468b5cb1c4ab05f0a1e991561d51d51a2beb11704c29260a9`.
