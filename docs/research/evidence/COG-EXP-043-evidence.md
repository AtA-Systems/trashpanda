# First-answer execution evidence

Owner: [COG-EXP-043](../record/COG-EXP-043.md) · [Protocol](../../experiments/COG-EXP-043-protocol.md) · [Report](../../../reports/cognition/COG-EXP-043-report.md)

## Stock attempt 1 — transfer interruption

26 December 2026, 06:05:37–06:12:10 UTC, source `ec8eebf`, one Tesla T4, seed 42 planned. During stock C14 assembly, `AutoModelForCausalLM.from_pretrained` failed in the Hugging Face HTTP download with `requests.exceptions.ChunkedEncodingError` (4,633,925,087 bytes read, 320,922,305 more expected). Private stderr SHA-256 `04924df2c4aecf328a26e595a2c4d4f7b1b433a215870ac6d3a761df5fdd4693`. The private output stream was empty. No deployment header, generated answer or score. Verified release, zero assignments and no remaining session. Recovery is limited to pre-inference transient retries within the original 07:35:37 UTC deadline.

## Stock attempt 2 — complete

26 December 2026, 06:18:43–06:30:38 UTC through local grading. Source `45490c9`, new Tesla T4 after more than six minutes from release, original deadline retained. [Stock receipt](../../../reports/cognition/COG-EXP-043-stock.json): seed 42, 24 first answers, 3,288 generated tokens, prompt fingerprint `32befe4149fee1302315848944c16735a3638a42cd31df99e7d26badd5ca7b8d`. All 26 records verified; release and zero assignments confirmed before controller grading. Two WASI passes and a separate replay agreed exactly. Private stream SHA-256 `7b1181b98d1c2fb07a3b514827146204cea276331d97f4933238e1cd2ca6622c`. Load 333.74 s, generation 344.92 s (9.53 output tokens/s including batching), peak allocated 10.34 GiB. No caps, no format failures, one syntax failure. The first public pass failing hidden checks in source order was negative `carton-digit` (assertion); plain `dial-prefix` failed at runtime on the combined suite.

## Targeted replacement, step 64 — complete

26 December 2026, 06:37:55–06:54:58 UTC through local grading. Source `e6b5415`, one Tesla T4, seed 42, first attempt. [Targeted step-64 receipt](../../../reports/cognition/COG-EXP-043-target64.json): verified the 032 parent hash, stock token fingerprint, all 26 records and release with zero assignments. Two controller WASI passes and independent replay agreed. Private stream SHA-256 `4a22856e5271b126b8eb2671669e5200de51e838271712b8de86f1abb45645f6`. Load 338.55 s, generation 649.52 s for 3,867 tokens (5.95 tokens/s including batching), peak allocated 10.94 GiB. One cap and format failure on the same answer (plain `log-runs`), no syntax failures. Plain `sheet-range` and negative `switch-settle` passed public checks but failed hidden assertions. No answer was text-identical to stock.

## Targeted replacement, step 512 — complete

26 December 2026, 06:57:59–07:13:07 UTC through grading. Source `29e9427`, one Tesla T4, seed 42, first attempt. [Targeted step-512 receipt](../../../reports/cognition/COG-EXP-043-target512.json): verified 042 checkpoint hash, matching stock input fingerprint, all 26 records, release and zero assignments. Two WASI grades and independent replay agreed. Private stream SHA-256 `e2cc266a812440136298d10cf7086dd29cbab4f833bd937a545958d4994b83d7`. Load 301.55 s, generation 571.41 s for 3,623 tokens (6.34 tokens/s including batching), peak allocated 10.94 GiB. One cap, one format failure, two syntax failures and four runtime failures. No identical answers versus step 64 or stock. Only negative `switch-settle` passed public but failed hidden checks.

Supplemental, not scored: for both wordings at both steps, independently run the two `dial-prefix` modules in WASI. On `tariff('+123', [('00 1',8),('+1',0)])`, asserting 8 failed and asserting 0 passed in all four cases. On `tariff('123',[('2',1)])`, asserting `None` passed twice at step 64 but both step-512 answers raised runtime errors. The frozen tie test priced the first matching rule lower and thus could not distinguish first from cheapest in the one-pass answers.

## Copied replacement, step 64 — complete

26 December 2026, 07:18:18–07:30:08 UTC through grading. Source `2a190cb`, one Tesla T4, seed 42, first attempt. [Copied step-64 receipt](../../../reports/cognition/COG-EXP-043-copied64.json): verified the interrupted pilot checkpoint digest, stock prompt fingerprint and all 26 records. Release and zero assignments confirmed. Two WASI grades and independent replay agreed. Private stream SHA-256 `8c3a628d83a9fc7d02876af503084995eddee0fbc1173114704dabde45c6f14e`. Load 365.84 s, generation 308.97 s for 2,837 tokens (9.18 tokens/s including batching), peak allocated 10.32 GiB. No caps, syntax or format failures. Five answers matched target64 text exactly, none matched stock. Both `carton-digit` answers passed public checks and failed hidden assertions. Isolated WASI tests confirmed both accepted `٠0`. The supplemental reversed-price tariff check described above failed under both wordings: both returned 0 rather than 8. No score changes.

## Copied replacement, step 512 — complete

26 December 2026, 07:38:04–07:48:50 UTC through grading. Source `e20dc52`, one Tesla T4, seed 42, first attempt. [Copied step-512 receipt](../../../reports/cognition/COG-EXP-043-copied512.json): verified the final 042 copied checkpoint digest, stock input fingerprint, all 26 records and release with zero assignments. Two WASI grades and independent replay agreed. Private stream SHA-256 `e1c2d86b9f56a124e1dcaeed53b363aa647abbc1d647901acde61b58c8db3f23`. Load 304.59 s, generation 299.39 s for 2,568 tokens (8.58 tokens/s including batching), peak allocated 10.33 GiB. No caps, syntax or format failures. Eighteen public assertions failed, three runtime errors and one timeout. Neither public pass failed hidden tests. No text matched copied step 64. Supplemental reversed-price WASI checks returned 0 instead of 8 for both wordings across all five configurations so far, including stock negative and copied step 512 plain, both frozen passes. Scores unchanged.

## Random replacement, step 64, attempt 1 — interrupted transfer

26 December 2026, 07:58:04–08:04:03 UTC. Source `6ae9d63`, one Tesla T4, seed 42 planned. The pretrained C14 download in `AutoModelForCausalLM.from_pretrained` raised `requests.exceptions.ChunkedEncodingError` (4,202,772,699 bytes read, 531,760,461 more expected). Private stderr SHA-256 `e889d236e58740f317001b1dbf06ffd11ba859b1a3e5a068721fe49b324c0d18`. Empty output, no deployment or inference. Confirmed release, zero active assignments and no remaining session. Rechecked the 032 random step-64 bundle against its published digest. The original deadline remains 09:28:04 UTC.

## Random replacement, step 64, attempt 2 — interrupted transfer

26 December 2026, 08:08:39–08:13:28 UTC. Source `cd1a43f`, one fresh Tesla T4, seed 42 planned. After more than four minutes from the prior release, another base-weight HTTP download failed in `from_pretrained` with `requests.exceptions.ChunkedEncodingError` (4,638,126,647 bytes read, 316,720,745 more expected). Private stderr SHA-256 `d9c1037a6de95e660035f1788c6a1a2e58eb8fd33dd495cb61f152c69f65e22b`. No deployment, zero output bytes, no answers. Verified termination, zero active assignments and successful controller restoration of the pinned step-64 bundle. Recovery retains the 09:28:04 UTC deadline.

## Random replacement, step 64, attempt 3 — complete

26 December 2026, 08:20:18–08:38:02 UTC through grading. Source `a9ccd7d`, one Tesla T4, seed 42, more than six minutes after prior release, original deadline retained. [Random step-64 receipt](../../../reports/cognition/COG-EXP-043-random64.json): verified 032 digest, stock prompt fingerprint, all 26 records, release and zero assignments. Two WASI grades and independent replay agreed. Private stream SHA-256 `3e9fb7507d7aabeaf764326a431399586c68705a9abd2ed4803efe52388d3685`. Load 371.20 s, generation 656.69 s for 3,820 tokens (5.82 tokens/s including batching), peak allocated 10.94 GiB. One cap and format failure on the same answer, no syntax failures. Three public passes failed hidden assertions. Both tariff answers returned 0 instead of 8 on the mixed-prefix supplemental check.

Additional WASI control on the preceding five configurations: use `+123` with two identical `+1` prefixes, prices 8 then 0 and then the reverse. Both stock, target64 and copied64 wordings and plain copied512 returned zero in either order. Both target512 wordings and negative copied512 returned the first price correctly in each order. Thus a failure with differently formatted prefixes alone cannot isolate tie behavior. These diagnostics do not alter scores.

## Random replacement, step 512 — complete

26 December 2026, 08:48:05–08:59:13 UTC through grading. Source `d2d5cd5`, one Tesla T4, seed 42, first attempt. [Random step-512 receipt](../../../reports/cognition/COG-EXP-043-random512.json): verified the 042 digest, stock input fingerprint, all 26 records, release and zero assignments. Two WASI grades and independent replay agreed. Private stream SHA-256 `a8478b77c05d4d32198d951678f1faa19777e1e2acc8923595b6b20e7d8dc838`. Load 380.14 s, generation 249.92 s for 2,520 tokens (10.08 tokens/s including batching), peak allocated 10.32 GiB. No caps or format failures, two syntax failures. Four public passes failed hidden checks (three assertions, one runtime). Two answers matched random step 64 exactly. Both mixed-prefix supplemental tariff probes returned 0 rather than 8; both no-match checks passed.

## LoRA, step 64 — complete

26 December 2026, 09:08:04–09:18:37 UTC through grading. Source `acfb6b4`, one Tesla T4, seed 42, first attempt. [LoRA step-64 receipt](../../../reports/cognition/COG-EXP-043-lora64.json): verified the 032 checkpoint digest, stock input fingerprint, all 26 records and release with zero assignments. Two WASI grades and independent replay agreed. Private stream SHA-256 `731ea312213fd86b612ebdf87604e273ea5e3a766eed0295de0e12dc7bfcd30c`. Load 303.50 s, generation 294.06 s for 2,684 tokens (9.13 tokens/s including batching), peak allocated 10.36 GiB. No caps, format or syntax failures. One public pass failed hidden assertions. Both supplemental mixed-prefix tariff probes returned 0 rather than 8; both no-match checks passed.
