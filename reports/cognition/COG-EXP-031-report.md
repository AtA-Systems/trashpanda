# Larger coding models on paired maintenance tasks

Owner: [COG-EXP-031](../../docs/research/record/COG-EXP-031.md) · [Protocol](../../docs/experiments/COG-EXP-031-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-031-evidence.md)

## Interrupted attempts

**C14 attempt 1 — unscored.** A checkpoint shard transfer ended 395,707,583 bytes short. No response was generated. This tells us nothing about the stock coding model’s accuracy or whether the workload fits in T4 memory. The runtime was released. Retry only the interrupted arm after backoff within its original 90 minutes.

## Full checks and repair

**Stock Qwen2.5-Coder-14B-Instruct (C14) solved three of twelve issues under both wordings after feedback.** None of the [earlier 4B or 7B configurations](COG-EXP-030-report.md) did. C14 retained C7’s negative cache pass and added six final passes: both parcel and configuration variants, plain cache and plain retry budget. Eight issues still failed under both wordings. These are paired results on previously inspected issues, not 24 independent trials or a general measure of engineering ability.

The stock 14B generalist (I14) solved only the plain alias-routing request, which C14 missed. C14 passed seven requests that I14 missed. Initial prompt token hashes matched, as did model size and NF4 settings. This favors the coding checkpoint on these issues, not a claim that size alone explains the gain or that we isolated the effect of a particular training stage.

**Trashpanda ICI solved queue delivery under both wordings where neither parent did, but trailed C14 overall.** Against C14 it gained both queue requests, shared the plain cache pass and lost both parcel requests, both configuration requests, negative cache and plain retry budget. Against I14 it gained both queue requests and plain cache but lost plain alias routing. Eight first responses failed the two-module format requirement. No repair succeeded in 21 attempts. The three visible passes all passed the combined checks, but one contained a bug those checks missed.

Public, full, hidden failures, format failures and caps describe first responses. Hidden failures passed public checks but failed the combined suite. Only public failures received one category-only repair.

| Arm | Wording | Public | Full | Hidden failures | Format | Capped | Recovered / attempted | Final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C14 | Plain | 8 | 4 | 4 | 0 | 0 | 0/4 | 4/12 |
| C14 | Negative | 6 | 2 | 4 | 0 | 0 | 1/6 | 3/12 |
| I14 | Plain | 4 | 1 | 3 | 0 | 0 | 0/8 | 1/12 |
| I14 | Negative | 3 | 0 | 3 | 0 | 0 | 0/9 | 0/12 |
| ICI | Plain | 2 | 2 | 0 | 4 | 1 | 0/10 | 2/12 |
| ICI | Negative | 1 | 1 | 0 | 4 | 0 | 0/11 | 1/12 |

| Arm | Stage | Both | Plain only | Negative only | Neither |
| --- | --- | --- | --- | --- | --- |
| C14 | First | 2 | 2 | 0 | 8 |
| C14 | Final | 3 | 1 | 0 | 8 |
| I14 | First | 0 | 1 | 0 | 11 |
| I14 | Final | 0 | 1 | 0 | 11 |
| ICI | First | 1 | 1 | 0 | 10 |
| ICI | Final | 1 | 1 | 0 | 10 |

## Case notes

**C14 — parcel billing.** Both answers migrated the receipt caller to pass the supplied units through to the fee function. The plain answer rounded each started kilogram up correctly. The negative answer truncated fractional kilograms, making a small parcel free. Told only that an assertion failed, it added 0.999 before truncation and passed all checks. This is a successful repair on the tested inputs, not proof that the floating-point shortcut is universally sound.

**C14 — draft history.** The plain fix passed visible checks but compared only keys present in the incoming document. Saving an empty document after a populated one therefore looked like no change. Restoring it returned the old contents instead of an empty document. Neither wording passed the combined suite.

**I14 — cache misses and aliases.** The plain cache fix passed the visible examples but treated a cached `None` as a missing entry. A second read called a failing loader instead of returning the saved value. For aliases the plain version correctly rejected cycles. The negative version accepted a self-link as a destination despite detecting longer cycles. Neither defect triggered feedback because both passed visible checks. None of the 17 eligible repairs recovered a full pass.

**ICI — delivery order and a false positive.** Both queue fixes sent the front item before removing it, preserved it on a send exception and distinguished zero from an unlimited budget. In contrast, the negative cache fix tried to delete a locale rather than matching tuple keys. The plain fix passed all frozen checks but silently swallowed loader exceptions. The checks accepted `LookupError`, which also caught the replacement `KeyError` from reading an absent key. When cached values were falsy, the test loader raised rather than returning a different value, masking an unnecessary reload.

Two post-hoc WASI probes confirmed the gap: with `None` cached, a loader returning a new label overwrote the stored value; on a fresh miss the caller did not receive the loader’s `ValueError`. C14 passed both probes. These diagnostics do not change registered scores. The queue result is one issue, not evidence of a general hybrid advantage.

## Deployment

Successful attempt only. Load includes assembly. Memory figures are PyTorch allocations in GiB; overall peak includes both setup and generation. Throughput counts generated tokens including EOS and repairs over elapsed time including public checks, not pure decoding.

| Arm | Load s | Elapsed s | Tokens | Tokens/s | Resident | Assembly peak | Generation peak | Overall peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C14 | 284.72 | 506.25 | 4,071 | 8.04 | 9.86 | 10.47 | 10.39 | 10.47 |
| I14 | 381.81 | 774.38 | 5,281 | 6.82 | 9.87 | 11.28 | 10.57 | 11.28 |
| ICI | 701.28 | 1,633.86 | 8,150 | 4.99 | 9.87 | 11.28 | 11.52 | 11.52 |
