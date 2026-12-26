# Does a public test improve a second attempt?

Owner: [COG-EXP-045](../../docs/research/record/COG-EXP-045.md) · [Protocol](../../docs/experiments/COG-EXP-045-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-045-evidence.md)

## Stock blind review: 16 of 17 answers repeated verbatim

Asked to review its previous work without seeing a diagnostic, stock NF4 Qwen2.5-Coder-14B-Instruct fixed **0/17** public failures. Only the plain `profile-gaps` answer changed, and it still failed an assertion. The seven original public passes were retained, including two that failed hidden checks. Full passes therefore stayed at **5/24 prompts and 1/12 issues under both wordings** (`sheet-range`). This tests one greedy review instruction, not independent sampling or a debugger with execution access.

## Stock informed review: one visible fix, no full recovery

Seeing the public test and failure category changed five answers rather than one. Public passes rose from seven to eight, but **0/17 revisions passed the full suite**. Full results stayed at 5/24 prompts and 1/12 paired issues: zero wins, zero losses and twelve ties against both blind review and the original baseline.

On plain `switch-settle`, the model changed the trigger from “at least the threshold” to “exactly the threshold.” That stopped repeat notifications during a long run and passed the visible example. It still tracked only the previous raw sample, not the last confirmed state. After a single noisy zero interrupted a confirmed run of ones, the next two ones caused another notification even though the switch had never changed. The patch fixed the visible symptom, not the underlying state tracking.

## Copied step 64 blind review: a correct quota repair

The copied model changed three of 13 answers and made **one full repair**. It passed 12 public and 10 full checks across 24 prompts, up from 11 and nine. The paired result stayed at **4/12** because only the negative quota prompt was fixed.

For five blocks and three equal weights, the original allocator awarded both leftover blocks to the first recipient. The revision marked each selected remainder ineligible for subsequent awards, producing the required 2, 2, 1 split. This fixed the underlying repeat-award bug without seeing the public check. It also passed hidden checks including zero blocks and integer arithmetic above floating-point precision.

## Copied informed review, attempt 1 — unscored

The base model download stopped before inference. The T4 was released; no revision was attempted. This interruption provides no evidence about feedback quality.

## Copied informed review, attempt 2 — unscored

The second base download ended 612,091,103 bytes short. No answer was generated. The runtime was released and all 13 original inputs and the checkpoint were verified again.

## Copied informed review, attempt 3 — unscored

Another interrupted weight download prevented inference. The runtime was released. The repeated transfer failures leave the copied-model feedback comparison unresolved; they are not coding failures.

## Copied informed review and final comparison

**Public feedback changed more answers but added no full repair beyond blind review for either model.** The copied model recovered the same negative quota case as blind review. Both switch revisions passed the public check but failed hidden checks. In the first, the plain answer emitted an event exactly when a run reached threshold without comparing the bit to the confirmed state. There was no informed-only full recovery to inspect.

| Model and review | Changed | New public only | New full | Final public /24 | Final full /24 | Both /12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock blind | 1/17 | 0 | 0 | 7 | 5 | 1 |
| Stock informed | 5/17 | 1 | 0 | 8 | 5 | 1 |
| Copied blind | 3/13 | 0 | 1 | 12 | 10 | 4 |
| Copied informed | 10/13 | 2 | 1 | 14 | 10 | 4 |

Within each model, informed versus blind had zero paired wins, zero losses and twelve ties. Each policy also tied its original baseline on every paired issue. Public passes were never reconsidered, so this policy cannot correct bugs hidden by the first public check. Both copied tariff answers remain known false positives under the extra probe. The models faced different eligible sets, and the copied checkpoint was selected on this panel. These results concern one greedy revision with test source and category, not iterative debugging or an independent comparison of model quality.
