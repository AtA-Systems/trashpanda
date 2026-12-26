# Public feedback and blind review evidence

Owner: [COG-EXP-045](../record/COG-EXP-045.md) · [Protocol](../../experiments/COG-EXP-045-protocol.md) · [Report](../../../reports/cognition/COG-EXP-045-report.md)

## Stock blind — complete

26 December 2026, 09:58:53–10:09:56 UTC through grading. Source `26cfd88`, one Tesla T4, seed 42, first corrected invocation, retaining the original 11:06:08 deadline. [Receipt](../../../reports/cognition/COG-EXP-045-stock-blind.json): verified 043 stock receipt and first-answer hashes, 17 eligible requests, 19 stream records and zero assignments after release. Controller WASI double grading reproduced byte-identically on separate replay. Private stream SHA-256 `78d1235e08755350c11f5ff02160b5c0e2763d9dd92fbc1e92fed564125a0e48`. Load 397.69 s, generation 229.45 s for 2,263 tokens, peak allocated 10.53 GiB. No caps or format failures; 15 assertions, one syntax error and one runtime error. No new public or full passes. The two original public-only passes were carried without revision. The original supplemental tariff result is unchanged because neither stock tariff answer was eligible.

## Stock informed — complete

26 December 2026, 10:18:04–10:28:44 UTC through grading. Source `c05c70d`, one Tesla T4, seed 42, first attempt. [Receipt](../../../reports/cognition/COG-EXP-045-stock-informed.json): input answer list byte-identical to blind, public checks and categories added to 17 revision requests. Verified parent, 19 stream records, release and zero assignments. Controller WASI double grading reproduced byte-identically on separate replay. Private stream SHA-256 `72277ebe3d4e7d464f6cd7af705a52a9effd2204a877dba39dafb5bfe83a4224`. Load 325.35 s, generation 278.47 s for 2,319 tokens, peak allocated 10.58 GiB. Twelve revisions repeated the original text. No caps or format errors; 14 public assertion failures, one syntax error and one runtime error. One new public-only pass, no full recovery. Both original public-only passes remained unchanged, including the negative tariff answer failing the supplemental probe.

## Copied step 64 blind — complete

26 December 2026, 10:38:00–10:46:28 UTC through grading. Source `c86ba33`, one Tesla T4, seed 42, first attempt. [Receipt](../../../reports/cognition/COG-EXP-045-copied64-blind.json): verified 043 parent and original answer hashes, copied checkpoint digest, 13 eligible requests, 15 stream records and release with zero assignments. WASI double grading reproduced byte-identically on separate replay. Private stream SHA-256 `0ccbd21e79ba300ec24ace6fbf29e64d0f2f7e2d9cb3c0786523d7f7e4208411`. Load 315.97 s, generation 156.03 s for 1,458 tokens, peak allocated 10.47 GiB. Ten revisions were unchanged, twelve failed assertions and one passed all tests. No caps, malformed answers or public-only recoveries. Two original public-only passes remained unchanged. Neither tariff response was eligible, so both still fail the supplemental reversed-price check.

## Copied step 64 informed, attempt 1 — interrupted transfer

26 December 2026, 10:48:02–10:53:38 UTC. Source `ba7d63f`, one Tesla T4, seed 42 planned. The base-weight download during NF4 assembly raised `requests.exceptions.ChunkedEncodingError` (3,396,346,088 bytes read, 1,589,865,192 more expected). Private stderr SHA-256 `27f6658752f4b2982f8369cfbf16467a1402503d462387d1f8803bb8aa8c5690`. No deployment header or revisions; output zero bytes. Confirmed termination and zero assignments. The 13 prior answers matched the blind input file byte-for-byte, and the controller restored the pinned copied step-64 checkpoint. Original deadline 12:03:02 UTC retained.

## Copied step 64 informed, attempt 2 — interrupted transfer

26 December 2026, 10:59:04–11:05:17 UTC. Source `79676c2`, one fresh Tesla T4, seed 42 planned. Over five minutes after prior release, the base-weight download again failed in NF4 assembly with `requests.exceptions.ChunkedEncodingError` (4,374,120,177 bytes read, 612,091,103 more expected). Private stderr SHA-256 `0cb741b90882b819cb1a003953f385cf1d63513443f0e98ed39c7afa0dc12363`. Zero output bytes; no deployment header or inference. Verified release, zero assignments, identical blind input file and controller restoration of the original copied checkpoint. The 12:03:02 UTC deadline remains unchanged.

## Copied step 64 informed, attempt 3 — interrupted transfer

26 December 2026, 11:10:02–11:14:50 UTC. Source `46c1737`, one fresh Tesla T4, seed 42 planned. More than four minutes after release, base-weight assembly again failed during HTTP transfer: `requests.exceptions.ChunkedEncodingError` (3,417,312,260 bytes read, 1,568,899,020 more expected). Private stderr SHA-256 `167ee0707270ac149e2aa7814bfcdfadfedd34c4210c2a83b3cd4d387fe1597a`. Zero output bytes, no deployment or inference. Verified termination, zero assignments, exact blind input match and successful restoration of the pinned step-64 checkpoint. Only one transient retry remains, within the original 12:03:02 UTC deadline.

## Copied step 64 informed, attempt 4 — complete

26 December 2026, 05:22:04–05:32:58 CST (Chicago) through grading. Source `3b4cf39`, one fresh Tesla T4, seed 42. Final permitted retry more than seven minutes after previous release, within the original 06:03:02 CST deadline. [Receipt](../../../reports/cognition/COG-EXP-045-copied64-informed.json): verified the pinned checkpoint and parent hashes, byte-identical input list to blind, all 15 stream records and release with zero assignments. Controller WASI double grading reproduced byte-identically on separate replay. Private stream SHA-256 `67b7cd0c9f67538d61e4824f9f66c2a3c906aef7ebcb126504e15368255e7e8a`. Load 462.68 s, generation 155.95 s for 1,478 tokens, peak allocated 10.52 GiB. Three unchanged answers, no caps or malformed responses. Ten public assertions failed. Two new public-only passes and one full recovery. The two carried public-only passes remained unchanged; both original tariff responses still failed the supplemental check.
