# Two-module Python maintenance on a T4

Owner: [COG-EXP-030](../../docs/research/record/COG-EXP-030.md)

**The quantized coding specialist passed all checks for only one issue under one wording.** C7 is stock Qwen2.5-Coder-7B-Instruct with NF4 projections. It passed 140/164 [standalone HumanEval functions](COG-EXP-029-report.md), but those tasks cannot predict this small diagnostic’s success rate. There is no external comparison panel for these original cases.

## Results

Each row covers the same 12 issues. Public and full counts are first responses. Hidden failures passed public checks but failed the combined suite. Only a public failure got one repair, with a category rather than the failing assertion. Final counts include unchanged public passes that also passed hidden checks. Format failures and caps refer to first responses.

| Model | Wording | Public | Full | Hidden failures | Format | Capped | Recovered / attempted | Final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C7 | Plain | 3 | 0 | 3 | 0 | 0 | 0/9 | 0/12 |
| C7 | Negative | 3 | 1 | 2 | 0 | 0 | 0/9 | 1/12 |
| III | Plain | 3 | 1 | 2 | 0 | 0 | 0/9 | 1/12 |
| III | Negative | 2 | 1 | 1 | 0 | 1 | 0/10 | 1/12 |

## Paired full-suite outcomes

| Model | Stage | Both | Plain only | Negative only | Neither |
| --- | --- | --- | --- | --- | --- |
| C7 | First | 0 | 0 | 1 | 11 |
| C7 | Final | 0 | 0 | 1 | 11 |
| III | First | 0 | 1 | 1 | 10 |
| III | Final | 0 | 1 | 1 | 10 |

## Case notes

**C7 — locale cache.** Both versions passed the visible checks for separate translations and clearing one locale. Under plain wording, the fix stored `None` when loading a label raised an exception. It re-raised the error but left an entry behind, so the next request would read a cached value rather than retry. The negative wording produced a fix that left the key absent and passed the full suite. This was the first hidden regression and the only wording-dependent full pass. One pair is not evidence that negation helps. No repair recovered a full pass.

**III — queue limit.** Stock 4B Instruct passed the visible queue checks but treated zero as an absent limit. An instruction to send zero items would instead drain the queue. This was the first hidden regression under plain wording.

**III — equal totals, different fixes.** For alias routing, the direct request produced code that accepted a self-reference as a terminal name. The negative request produced a visited-path check and correctly rejected cycles. The reverse happened for the shared retry budget: only the plain version passed. The negative version allocated a fresh budget to each job. None of 19 retries after public failures produced a full pass. These cases do not show a consistent direction of wording sensitivity.

## Resources

Elapsed time excludes loading and final independent grading but includes public checks and any repair generation. Peak is PyTorch GPU allocation. All runs use one Tesla T4.

| Model | Load s | Elapsed s | Peak GiB | Restarts |
| --- | --- | --- | --- | --- |
| C7 | 155.25 | 353.83 | 6.59 | 0 |
| III | 125.58 | 202.76 | 8.62 | 0 |

[Protocol](../../docs/experiments/COG-EXP-030-protocol.md) · [Receipts](../../docs/research/evidence/COG-EXP-030-evidence.md)
