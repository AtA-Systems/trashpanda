# Larger coding models on paired maintenance tasks

Owner: [COG-EXP-031](../../docs/research/record/COG-EXP-031.md) · [Protocol](../../docs/experiments/COG-EXP-031-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-031-evidence.md)

## Interrupted attempts

**C14 attempt 1 — unscored.** A checkpoint shard transfer ended 395,707,583 bytes short. No response was generated. This tells us nothing about the stock coding model’s accuracy or whether the workload fits in T4 memory. The runtime was released. Retry only the interrupted arm after backoff within its original 90 minutes.

## Full checks and repair

**Stock Qwen2.5-Coder-14B-Instruct (C14) solved three of twelve issues under both wordings after feedback.** None of the [earlier 4B or 7B configurations](COG-EXP-030-report.md) did. C14 retained C7’s negative cache pass and added six final passes: both parcel and configuration variants, plain cache and plain retry budget. Eight issues still failed under both wordings. These are paired results on previously inspected issues, not 24 independent trials or a general measure of engineering ability.

Public, full, hidden failures, format failures and caps describe first responses. Hidden failures passed public checks but failed the combined suite. Only public failures received one category-only repair.

| Arm | Wording | Public | Full | Hidden failures | Format | Capped | Recovered / attempted | Final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C14 | Plain | 8 | 4 | 4 | 0 | 0 | 0/4 | 4/12 |
| C14 | Negative | 6 | 2 | 4 | 0 | 0 | 1/6 | 3/12 |

| Arm | Stage | Both | Plain only | Negative only | Neither |
| --- | --- | --- | --- | --- | --- |
| C14 | First | 2 | 2 | 0 | 8 |
| C14 | Final | 3 | 1 | 0 | 8 |

## Case notes

**C14 — parcel billing.** Both answers migrated the receipt caller to pass the supplied units through to the fee function. The plain answer rounded each started kilogram up correctly. The negative answer truncated fractional kilograms, making a small parcel free. Told only that an assertion failed, it added 0.999 before truncation and passed all checks. This is a successful repair on the tested inputs, not proof that the floating-point shortcut is universally sound.

**C14 — draft history.** The plain fix passed visible checks but compared only keys present in the incoming document. Saving an empty document after a populated one therefore looked like no change. Restoring it returned the old contents instead of an empty document. Neither wording passed the combined suite.

## Deployment

Successful attempt only. Load includes assembly. Memory figures are PyTorch allocations in GiB; overall peak includes both setup and generation. Throughput counts generated tokens including EOS and repairs over elapsed time including public checks, not pure decoding.

| Arm | Load s | Elapsed s | Tokens | Tokens/s | Resident | Assembly peak | Generation peak | Overall peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C14 | 284.72 | 506.25 | 4,071 | 8.04 | 9.86 | 10.47 | 10.39 | 10.47 |
