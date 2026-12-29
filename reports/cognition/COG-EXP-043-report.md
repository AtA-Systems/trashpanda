# First-answer maintenance after one and eight training passes

Owner: [COG-EXP-043](../../docs/research/record/COG-EXP-043.md) · [Protocol](../../docs/experiments/COG-EXP-043-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-043-evidence.md)

## Stock attempt 1 — unscored

A pretrained weight download ended 320,922,305 bytes short. The T4 was released before any generation. This is a transfer failure, not a failed coding task.

## Stock 14B baseline: one issue passed under both wordings

The unmodified NF4 Qwen2.5-Coder-14B-Instruct passed public checks on **4/12 plain and 3/12 negative** prompts. Full checks reduced these to **3/12 and 2/12**. Only `sheet-range` passed both ways. The plain wording also succeeded on `log-runs` and `tile-recency`; the negative wording also succeeded on `dial-prefix`. These are paired prompts, not 24 independent issues. There was no repair round.

On negative `carton-digit`, the model correctly weighted digits from the right and compared the check digit separately. But it used Python’s `isdigit()` without an ASCII check. It therefore accepted a payload containing Arabic-Indic zero followed by an ASCII zero check digit. Passing the public example concealed a validation error despite the instruction not to accept malformed codes. This example does not establish a general wording effect.

## Targeted replacement after one pass: different fixes, same overall count

The trained replacement passed public checks on **3/12 plain and 4/12 negative** prompts and full checks on **2/12 and 3/12**. It solved `tile-recency` and `dial-prefix` both ways but lost stock’s consistent `sheet-range` fix: **2/12 versus 1/12**, two paired wins, one loss and nine ties. Both models passed five individual prompts. This small change in consistency is not enough to establish an advantage from channel selection.

On plain `sheet-range`, the model fixed column naming across Z and AA and included the endpoint. But its loop ran only when the first index was at most the last. For columns 704 down to 702 it returned an empty list instead of AAB, AAA, ZZ. The negative wording passed, as did both stock answers. The other lost stock pass, plain `log-runs`, hit the 1,024-token cap without two extractable modules.

## Targeted replacement after eight passes: no net gain

Public checks passed on **2/12 plain and 3/12 negative** prompts. Full checks passed on **2/12 of each**, down from five individual passes to four. Both wordings passed on **2/12** issues, unchanged from step 64 (one win, one loss, ten ties). Versus stock, two wins, one loss and nine ties. This is not evidence of equivalence.

- **Gain:** `console-tabs` now moved a full tab width when already at a stop. At column 8 with width 4, the plain one-pass answer returned zero spaces instead of four.
- **Loss:** `dial-prefix` went from passing both ways to runtime errors. The plain eight-pass answer stripped `00` without adding `+` and returned an uninitialized price if nothing matched. The earlier passes also hid a defect: both one-pass answers chose the cheaper tied rule instead of the first. Reversing the prices in a separate WASI check exposed this without changing frozen scores.
- **Hidden regression:** negative `switch-settle` counted consecutive samples but did not track the last confirmed bit. It could announce the same state twice. Public checks missed that distinction.

## Copied replacement after one pass: more passes, one confirmed false positive

Initializing the same 37 selected channels from their pretrained values before training produced **4/12 paired passes**, versus 1/12 stock (three wins, no losses, nine ties) and 2/12 freshly initialized at the same step (two wins, no losses, ten ties). Public checks passed on 6/12 plain and 5/12 negative prompts; full checks passed on **5/12 and 4/12**. All five individual stock passes were retained. The four additional passes covered tab alignment under both wordings, negative tile recency and plain telephone tariffs.

The tariff gain needs qualification. Both tariff answers passed the frozen suite but selected the cheaper of two equally specific rules instead of the first when prices were reversed. And both carton validators accepted a non-ASCII zero despite the ASCII requirement. The higher frozen score is encouraging, but does not establish four correct implementations or a general advantage for copying weights. This was one seed on twelve issues, with the original packed weights still allocated.

## Copied replacement after eight passes: all four paired successes lost

The copied model fell from **4/12 to 0/12** under both wordings (zero gains, four losses, eight ties). Public and full results were both **2/12 plain and 0/12 negative**. Only plain tile recency and telephone tariffs survived from the nine individual passes. Even that tariff answer failed the additional tie check. On paired issues the eight-pass checkpoint lost one against stock and two against freshly initialized step 512, with no wins against either.

The first lost issue, `console-tabs`, shows a caller regression. Both answers retained the correct tab-width helper but replaced the running display column with the input character index. That index ignores expansion of earlier tabs and never resets at a newline. One pass had handled both requirements. The decline agrees with worsening held-out likelihood for this intervention, but the same likelihood direction did not predict a paired score decline for fresh initialization. These results concern repeated exposure to the same examples, not additional distinct data.

## One-pass random control, attempt 1 — unscored

The base model transfer stopped 531,760,461 bytes short. No answer was generated. The T4 was released and the existing random-channel checkpoint remained intact.

## One-pass random control, attempt 2 — unscored

The base download again ended prematurely, this time 316,720,745 bytes short. No inference ran. The runtime was released and the checkpoint verified. Neither interruption measures the random intervention’s coding performance.

## One-pass random control: no paired advantage for selection

Random replacement passed public checks on **3/12 plain and 4/12 negative** prompts and full checks on **2/12 for each wording**. It passed the same two issues both ways as fresh targeted replacement: tile recency and telephone tariffs. That gives 12 paired ties against targeted, and two wins, one loss and nine ties against stock. Both random tariff answers failed the additional reversed-price check.

Despite disjoint channel sets, **21 of 24 answers were text-identical** to the targeted model’s. The sole full-verdict difference was negative spreadsheet ranges: targeted passed, while random used the same ascending-only loop under both wordings. The first hidden failure was the plain version of that bug. This single random draw does not establish equivalence, but the paired results give no reason to prefer the selection rule here.

## Eight-pass random control: only tile recency survived

Public checks passed on **3/12 prompts per wording**, but full checks passed on **1/12 per wording**. Tile recency was the only paired success. Against random step 64 this was zero wins, one loss and eleven ties. Against stock it was one win and one loss; against targeted step 512 the only difference in paired success was tab alignment, which targeted passed and random missed.

Both tariff answers now stripped the leading `00` without replacing it with `+`. This broke the public example and lost the earlier paired pass, which itself had missed the supplemental tie case. The first hidden regression, negative `switch-settle`, still counted matching samples without checking whether the confirmed value actually changed. At threshold one, even an initial zero was reported as a change from zero.

## One-pass LoRA: same five full passes as targeted replacement

LoRA passed **3/12 public checks per wording** and **2/12 plain and 3/12 negative** full suites. Tile recency and telephone tariffs passed both ways, matching the one-pass random and targeted replacements at **2/12**. Against stock that is two wins, one loss and nine ties. Only four responses were text-identical to targeted replacement, yet all 24 full pass/fail outcomes matched. The lower reference loss for LoRA did not translate to more fixes.

The plain spreadsheet answer handled ascending ranges only. The negative answer explicitly switched to a descending range when necessary, passing the hidden check. Neither tariff answer met the supplemental reversed-price requirement despite passing the frozen tests.

## Eight-pass LoRA: only one individual pass

Public checks passed on two plain and one negative prompt. Only plain tile recency passed all tests. The negative answer returned immediately on a cache miss, never inserting the tile. Starting empty, the cache therefore stayed empty. Both tariff answers replaced every `00` rather than just the leading pair. The public example worked, but internal zeros were corrupted.

## Comparison across all nine configurations

**No intervention improved its paired count with seven extra passes.** A pass here means all frozen checks, not demonstrated correctness beyond them. Each row has 12 issues and 24 first answers. The last column compares eight passes against one within the same intervention, counting issues, not independent prompts.

| Configuration | Public plain / negative | Full plain / negative | Both /12 | Wins / losses / ties |
| --- | ---: | ---: | ---: | ---: |
| Stock NF4 | 4 / 3 | 3 / 2 | 1 | — |
| Targeted 64 | 3 / 4 | 2 / 3 | 2 | — |
| Targeted 512 | 2 / 3 | 2 / 2 | 2 | 1 / 1 / 10 |
| Copied 64 | 6 / 5 | 5 / 4 | 4 | — |
| Copied 512 | 2 / 0 | 2 / 0 | 0 | 0 / 4 / 8 |
| Random 64 | 3 / 4 | 2 / 2 | 2 | — |
| Random 512 | 3 / 3 | 1 / 1 | 1 | 0 / 1 / 11 |
| LoRA 64 | 3 / 3 | 2 / 3 | 2 | — |
| LoRA 512 | 2 / 1 | 1 / 0 | 0 | 0 / 2 / 10 |

The best observed count came from training the selected slices from pretrained values for one pass, not from choosing channels alone. One of those four successes hid a tariff bug. Targeted replacement tied random and LoRA on exactly the same issues after one pass. After eight it led random by one issue and LoRA and copied by two. No configuration solved even half the panel consistently. Wording differences varied by model and issue.

Together with the [loss curves](COG-EXP-042-report.md), these results argue against simply repeating these 32 training issues more often. They do not establish a general initialization or selection advantage. This is one seed, a small validation panel whose reference losses were already inspected, and one final-layer budget. The study did not test more distinct examples, physically reclaim storage or measure frontier-model parity.
