# First-answer execution evidence

Owner: [COG-EXP-043](../record/COG-EXP-043.md) · [Protocol](../../experiments/COG-EXP-043-protocol.md) · [Report](../../../reports/cognition/COG-EXP-043-report.md)

## Stock attempt 1 — transfer interruption

26 December 2026, 06:05:37–06:12:10 UTC, source `ec8eebf`, one Tesla T4, seed 42 planned. During stock C14 assembly, `AutoModelForCausalLM.from_pretrained` failed in the Hugging Face HTTP download with `requests.exceptions.ChunkedEncodingError` (4,633,925,087 bytes read, 320,922,305 more expected). Private stderr SHA-256 `04924df2c4aecf328a26e595a2c4d4f7b1b433a215870ac6d3a761df5fdd4693`. The private output stream was empty. No deployment header, generated answer or score. Verified release, zero assignments and no remaining session. Recovery is limited to pre-inference transient retries within the original 07:35:37 UTC deadline.
