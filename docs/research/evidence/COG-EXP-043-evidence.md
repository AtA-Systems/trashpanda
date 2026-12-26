# First-answer execution evidence

Owner: [COG-EXP-043](../record/COG-EXP-043.md) · [Protocol](../../experiments/COG-EXP-043-protocol.md) · [Report](../../../reports/cognition/COG-EXP-043-report.md)

## Stock attempt 1 — transfer interruption

26 December 2026, 06:05:37–06:12:10 UTC, source `ec8eebf`, one Tesla T4, seed 42 planned. During stock C14 assembly, `AutoModelForCausalLM.from_pretrained` failed in the Hugging Face HTTP download with `requests.exceptions.ChunkedEncodingError` (4,633,925,087 bytes read, 320,922,305 more expected). Private stderr SHA-256 `04924df2c4aecf328a26e595a2c4d4f7b1b433a215870ac6d3a761df5fdd4693`. The private output stream was empty. No deployment header, generated answer or score. Verified release, zero assignments and no remaining session. Recovery is limited to pre-inference transient retries within the original 07:35:37 UTC deadline.

## Stock attempt 2 — complete

26 December 2026, 06:18:43–06:30:38 UTC through local grading. Source `45490c9`, new Tesla T4 after more than six minutes from release, original deadline retained. [Stock receipt](../../../reports/cognition/COG-EXP-043-stock.json): seed 42, 24 first answers, 3,288 generated tokens, prompt fingerprint `32befe4149fee1302315848944c16735a3638a42cd31df99e7d26badd5ca7b8d`. All 26 records verified; release and zero assignments confirmed before controller grading. Two WASI passes and a separate replay agreed exactly. Private stream SHA-256 `7b1181b98d1c2fb07a3b514827146204cea276331d97f4933238e1cd2ca6622c`. Load 333.74 s, generation 344.92 s (9.53 output tokens/s including batching), peak allocated 10.34 GiB. No caps, no format failures, one syntax failure. The first public pass failing hidden checks in source order was negative `carton-digit` (assertion); plain `dial-prefix` failed at runtime on the combined suite.

## Targeted replacement, step 64 — complete

26 December 2026, 06:37:55–06:54:58 UTC through local grading. Source `e6b5415`, one Tesla T4, seed 42, first attempt. [Targeted step-64 receipt](../../../reports/cognition/COG-EXP-043-target64.json): verified the 032 parent hash, stock token fingerprint, all 26 records and release with zero assignments. Two controller WASI passes and independent replay agreed. Private stream SHA-256 `4a22856e5271b126b8eb2671669e5200de51e838271712b8de86f1abb45645f6`. Load 338.55 s, generation 649.52 s for 3,867 tokens (5.95 tokens/s including batching), peak allocated 10.94 GiB. One cap and format failure on the same answer (plain `log-runs`), no syntax failures. Plain `sheet-range` and negative `switch-settle` passed public checks but failed hidden assertions. No answer was text-identical to stock.
