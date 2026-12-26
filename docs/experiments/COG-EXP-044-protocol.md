# Does showing the public check improve a second attempt?

Owner: [COG-EXP-044](../research/record/COG-EXP-044.md)

## Scope

Use the existing [first answers](COG-EXP-043-protocol.md) from stock C14 and copied step 64. The latter was chosen after inspecting earlier scores to follow up a promising initialization, not to estimate the best intervention on new issues. No new first answers or training. This is a within-model comparison of two feedback policies on twelve known issues, not an independent validation of the model ranking. The prompts, tests and prior responses are frozen. In particular, the known telephone-tariff blind spot stays in the primary score.

## Design

Stock blind, stock informed, copied64 blind, copied64 informed, in that order. Each policy keeps first public passes even when they concealed regressions. For every first public failure give the model its original request and own complete prior answer and ask once for a replacement. The blind control reviews without a diagnostic; informed additionally sees the public test and failure category. Never show hidden checks, outcomes, references, the other model's answers or supplemental probes. The policy of requesting a revision only after failure is common to both. Seeing test source and category is a combined intervention, not a test of traceback content alone. Same revision count, generation cap and batch size within each model, not equal prompt lengths, actual token counts or FLOPs. Stock and copied have different eligible sets; do not rank models on raw recovery fractions.

## Endpoints

For each policy count issues passing all frozen checks under both wordings, including carried answers. Primary comparison: informed versus blind paired wins, losses and ties per model. Report both versus the unchanged first-answer baseline; separately count new public passes, new full passes and public-only fixes per eligible answer, caps, malformed answers, and unchanged public passes that still fail hidden checks. Record elapsed time, output tokens and peak allocation. Inspect the first informed-only full recovery and first informed public-only recovery per model in source order, if any. Report the supplemental reversed-price tariff check outside the score. Use no hidden result for revision or selection. No claim of significance or new-task transfer.

## Execution limits

Reuse the 043 model, template, seed 42, greedy batch four and 1,024-token generation cap on one T4 per invocation. Recheck source and first-answer fingerprints before generation. Grade on a separate controller in the same isolated WASI environment twice after verified release. Never execute responses natively. Retain generated text privately and publish only sanitized receipts. No partial-panel scores. Allow at most 75 minutes per policy including recovery and scoring, starting only with full headroom before 26 December 2026 15:17 UTC. Only pre-inference transient transfer failures qualify for retries, up to three with exponential backoff from 60 seconds, after separate verification and publication and within the original deadline. No replay of completed work.

## Replay

Use the [043 environment and deployment](COG-EXP-043-protocol.md) and `python -m scripts.ms8_feedback` from the repository root. For each `ARM` (`stock` or `copied64`) and `MODE` (`blind` or `informed`):

1. On the controller, run `prepare ARM MODE FIRST > input.json`, where `FIRST` is the corresponding original private 043 JSONL. This verifies the pinned published receipt and stream digest, selecting 17 stock or 13 copied failures. Each request uses only its own previous response; the runner uses the receipt to verify response hashes and identify public failures. No hidden test or hidden outcome enters the messages.
2. On a T4, run `generate ARM MODE input.json [CHECKPOINT] > revisions.jsonl`. Supply the 042 interrupted step-64 bundle only for copied64. Include the corresponding published 043 JSON receipt. Use a separate process per policy. The scoped adapter reuses the original generation and validation code. Revision record hashes cover serialized conversation turns, with a separate token fingerprint in the header.
3. On the controller with the original verified WASI assets and Wasmtime 51.0.0, run `grade ARM MODE FIRST revisions.jsonl > result.json`. It checks response identities and performs two independent grading passes. A null revision means the first public pass was retained.

Exact replay requires the private first-answer streams and, for copied64, private trained weights. For independent replication produce new streams following 043, recompute the parent receipts and private hashes and pin those new receipts in a separate replication before generating revisions. Do not substitute regenerated answers for these observations.
