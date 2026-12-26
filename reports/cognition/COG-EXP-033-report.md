# Fresh maintenance after 14B post-training

Owner: [COG-EXP-033](../../docs/research/record/COG-EXP-033.md) · [Protocol](../../docs/experiments/COG-EXP-033-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-033-evidence.md)

**Deferred after four of six configurations.** No tested configuration solved a fresh issue even under one wording. Targeted replacement therefore cannot meet the registered requirement to outperform stock, random replacement and LoRA. A zero count throughout gives little information about relative ability. The two mask-only comparisons remain unmeasured while the campaign prioritizes a larger coding model. The short training schedule had no longer-duration control, so these results cannot distinguish insufficient training from limitations of the intervention.

## Interrupted attempts

**Stock attempt 1 — unscored.** A pretrained weight transfer ended 1,727,544,711 bytes short. The T4 was released before any answers were generated. This was a download failure, not a failed engineering task or an out-of-memory result. Retain the original 90-minute arm budget for recovery.

## Stock coding specialist

**Stock NF4 Qwen2.5-Coder-14B-Instruct solved zero of twelve fresh issues under both wordings.** It also had no full passes under either wording alone. Nine first answers passed visible checks; seven then failed assertions and both circular-write answers timed out in the combined suite. A timeout is not proof of incorrect logic. The other 15 requests each received one repair with only a public failure category. None recovered. These tasks differ from the earlier maintenance panel, so the lower count is not a regression on the same inputs.

The first hidden failure was plain handle cleanup. The fix closed handles in reverse order, but popped them from a list it had to preserve. It swallowed ordinary close errors and stopped cleanup when a broader exception escaped. The public example did not expose those defects. There was no wording-dependent full pass or successful repair to inspect.

**Why did both circular-write fixes time out?** Both stock answers retried the same bytes after the writer accepted zero, rather than returning the count immediately. On a one-byte buffer a bounded post-hoc test caught a second write under each wording. Both also treated Boolean `True` as a valid count, despite the requirement for a built-in integer. The reference passed both probes. These separate checks establish concrete defects without changing the registered timeout verdicts.

## Targeted channel replacement

**The trained replacement did not improve the primary outcome: both target and stock solved zero issues.** Seven first responses passed public checks, versus nine for stock. All seven failed hidden assertions. No repair recovered a full pass in 17 attempts. With no discordant full passes the exact test has no power to distinguish these configurations; the tie is not evidence of equivalence.

The plain handle cleanup answer again removed entries from the caller’s list and discarded ordinary close errors. Neither wording of the circular-buffer task produced two extractable modules before the 1,024-token cap. These were format failures, unlike the stock runtime timeouts. No wording-specific full pass or successful repair was available to inspect. The targeted fit’s off-task loss increase therefore has no demonstrated engineering payoff on this panel.

## Random channel replacement

**Targeted and random replacement had the same verdicts on every first answer and every repair.** Both passed seven visible checks but no full suite. The first hidden failure was again plain handle cleanup: the random replacement also removed handles from a list it should have left intact and suppressed ordinary close exceptions. Neither a wording-dependent full pass nor a successful repair occurred.

A post-hoc digest comparison found identical response text on 19 of 24 first answers and 12 of 17 repairs. The remaining differences did not change the verdicts. This single random selection does not establish equivalent behavior outside the tested panel.

## Conventional LoRA

Five first answers passed public checks, but all five failed hidden assertions. None of 19 repairs recovered. Eight first answers hit the cap without two extractable modules, versus two for each replacement and none for stock. This happened under both wordings of dependency scheduling, peak metering, transferable ballots and circular writes. The elapsed time includes repairs and checks, not just decoding.

In the first hidden failure, plain handle cleanup, LoRA preserved the list by iterating in reverse rather than popping entries. It still swallowed ordinary close failures and could abandon cleanup on broader exceptions. This is one partial fix, not a full pass. No successful repair or wording-dependent full pass was available.

Each row covers the same 12 issues. Public, full, hidden failures, format failures and caps refer to first answers. Elapsed seconds include public checks and repair generation but exclude independent regrading. Allocation is measured by PyTorch on one T4.

## Paired issues

| Arm | Stage | Both | Plain only | Negative only | Neither | Final passes under both wordings |
| --- | --- | --- | --- | --- | --- | --- |
| stock | first | 0 | 0 | 0 | 12 | — |
| stock | final | 0 | 0 | 0 | 12 | — |
| target | first | 0 | 0 | 0 | 12 | — |
| target | final | 0 | 0 | 0 | 12 | — |
| random | first | 0 | 0 | 0 | 12 | — |
| random | final | 0 | 0 | 0 | 12 | — |
| lora | first | 0 | 0 | 0 | 12 | — |
| lora | final | 0 | 0 | 0 | 12 | — |

## First answers and repairs

| Arm | Wording | Public | Full | Hidden failures | Format | Capped | Recovered / attempted | Final full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stock | plain | 4 | 0 | 4 | 0 | 0 | 0/8 | 0 |
| stock | negative | 5 | 0 | 5 | 0 | 0 | 0/7 | 0 |
| target | plain | 3 | 0 | 3 | 1 | 1 | 0/9 | 0 |
| target | negative | 4 | 0 | 4 | 1 | 1 | 0/8 | 0 |
| random | plain | 3 | 0 | 3 | 1 | 1 | 0/9 | 0 |
| random | negative | 4 | 0 | 4 | 1 | 1 | 0/8 | 0 |
| lora | plain | 3 | 0 | 3 | 4 | 4 | 0/9 | 0 |
| lora | negative | 2 | 0 | 2 | 4 | 4 | 0/10 | 0 |

## T4 deployment

| Arm | Load s | Elapsed s | Resident GiB | Load peak GiB | Generation peak GiB | Overall peak GiB |
| --- | --- | --- | --- | --- | --- | --- |
| stock | 317.84 | 1106.1 | 9.86 | 10.0 | 10.7 | 10.7 |
| target | 296.71 | 1838.2 | 9.87 | 10.0 | 11.83 | 11.83 |
| random | 368.92 | 1680.18 | 9.87 | 10.0 | 11.83 | 11.83 |
| lora | 359.86 | 3214.68 | 9.87 | 10.0 | 11.91 | 11.91 |

## Paired final comparisons

| Left | Right | Wins | Losses | Ties | Exact p | Only left | Only right |
| --- | --- | --- | --- | --- | --- | --- | --- |
| target | stock | 0 | 0 | 12 | 1.0 | — | — |
| target | random | 0 | 0 | 12 | 1.0 | — | — |
| target | lora | 0 | 0 | 12 | 1.0 | — | — |
