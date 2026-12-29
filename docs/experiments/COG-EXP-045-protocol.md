# Public feedback with isolated loader prompts

Owner: [COG-EXP-045](../research/record/COG-EXP-045.md)

## Frozen design

Adopt the [044 design, endpoints, order, limits and replay procedure](COG-EXP-044-protocol.md) unchanged except for the following correction and tighter first deadline. That study stopped before any revision or score. No first-answer generation is repeated. The question remains whether a public check and error category improve one revision over an equally budgeted blind review of the same failed answer.

Use `python -m scripts.ms8_revision` instead of `python -m scripts.ms8_feedback` for all three commands. The [entry point](../../scripts/ms8_revision.py) binds the original loader message function before the scoped revision adapter can alter it. Require matching function identity before setup. In clean CPU subprocesses test both import orders, original fingerprint stability and three-turn revision prompts for both models and policies before allocation. No change to generation, prompts or grading. The pinned parent streams and specific 043 receipt identities remain mandatory.

Stock blind must finish by 11:06:08 UTC on 26 December 2026, retaining the budget that started at 09:51:08. The failed loader study consumes time, not a new allocation window. For the other three policies retain 75 minutes each from first launch, no starts without headroom before 15:17 UTC. No retry for software defects. Only transient pre-inference transfer failures may be retried after verified publication as in 044.
