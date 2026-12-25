# MMLU-Pro direct choice on a Tesla T4

Owner: [COG-EXP-023](../../docs/research/record/COG-EXP-023.md)

**Thinking input and output blocks with the Instruct middle (TIT) beat both intact parents on this screen.** It answered 307 more questions correctly than Instruct and led both parents in 11 of 14 subjects. It trailed Instruct in history, law and philosophy. Parameter count and peak allocation matched the parents. This is an exploratory result on one prompt and test set; the same combination did not beat Instruct on [AIME](COG-EXP-022-report.md). A fresh task is needed to test transfer.

Intact Instruct led Thinking by 300 correct answers. Thinking outscored Instruct in math and business, but trailed in the other 12 subjects. Replacing the middle of Instruct with Thinking blocks reduced accuracy in every subject relative to both parents. The hybrid gained 535 correct answers over Instruct but lost 1,720, with no reduction in peak allocated memory.

Changing only Instruct’s output blocks and projection (IIT) gained 138 correct answers over intact Instruct, but required 388,956,160 extra parameters because the input embedding and output projection were no longer shared. TIT solved 169 more questions than IIT with fewer parameters and lower peak allocation.

Changing only Instruct’s input embedding and first nine blocks (TII) gained 171 correct answers over Instruct, again with untied weights. Combining both outer changes (TIT) gained 307, close to the sum of the individual gains (309). This descriptive comparison does not establish that the two effects are independent.

The opposite input swap (ITT) lost 647 correct answers relative to intact Thinking. The input change therefore had a different magnitude depending on which middle and output blocks were held fixed.

Replacing only Thinking’s output with Instruct’s (TTI) lost 414 correct answers relative to intact Thinking. Across all eight combinations, the four with the Instruct middle occupied the top four positions. Only TIT improved over both parents without extra parameters.

## Accuracy

Letters identify input, middle and output blocks in order: I = Qwen3-4B-Instruct-2507 and T = Qwen3-4B-Thinking-2507. We used zero examples, a common plain-text prompt and one forced answer choice. The [published panel](../../docs/research/evidence/COG-EXP-023-evidence.md#published-comparison-panel) uses five examples and different settings. Neighbors are numeric context, not head-to-head rankings.

| Combination | Correct | Published below | Published above |
| --- | --- | --- | --- |
| III | 5063/12032 (42.08%) | google/gemma-2-9b (41.03%) | Qwen/Qwen2.5-7B-Instruct (42.87%) |
| TTT | 4763/12032 (39.59%) | google/gemma-2-9b-it (38.75%) | google/gemma-2-9b (41.03%) |
| ITI | 3878/12032 (32.23%) | Qwen/Qwen2.5-3B (32.03%) | Qwen/Qwen2.5-3B-Instruct (32.55%) |
| TIT | 5370/12032 (44.63%) | google/gemma-2-27b-it (44.51%) | meta-llama/Llama-3.1-70B (46.54%) |
| IIT | 5201/12032 (43.23%) | Qwen/Qwen2.5-7B-Instruct (42.87%) | Qwen/Qwen2.5-7B (43.65%) |
| TII | 5234/12032 (43.50%) | Qwen/Qwen2.5-7B-Instruct (42.87%) | Qwen/Qwen2.5-7B (43.65%) |
| ITT | 4116/12032 (34.21%) | meta-llama/Llama-3.1-8B (32.88%) | meta-llama/Llama-3.1-8B-Instruct (37.98%) |
| TTI | 4349/12032 (36.15%) | meta-llama/Llama-3.1-8B (32.88%) | meta-llama/Llama-3.1-8B-Instruct (37.98%) |

## Paired comparisons

Wins and losses count questions only the first or only the second model got right. Ties include shared errors. Differences and 95% paired bootstrap intervals are in percentage points. These exploratory intervals describe variation across items, not repeated runs or selection across swaps.

| Comparison | Wins | Losses | Ties | Difference | 95% interval |
| --- | --- | --- | --- | --- | --- |
| TTT vs III | 810 | 1110 | 10112 | -2.49 | -3.21 to -1.79 |
| ITI vs III | 535 | 1720 | 9777 | -9.85 | -10.60 to -9.08 |
| ITI vs TTT | 537 | 1422 | 10073 | -7.36 | -8.07 to -6.64 |
| TIT vs III | 854 | 547 | 10631 | +2.55 | +1.95 to +3.17 |
| TIT vs TTT | 1268 | 661 | 10103 | +5.04 | +4.33 to +5.77 |
| IIT vs III | 289 | 151 | 11592 | +1.15 | +0.81 to +1.49 |
| IIT vs TTT | 1220 | 782 | 10030 | +3.64 | +2.91 to +4.39 |
| TII vs III | 655 | 484 | 10893 | +1.42 | +0.89 to +1.97 |
| TII vs TTT | 1132 | 661 | 10239 | +3.91 | +3.22 to +4.60 |
| ITT vs III | 656 | 1603 | 9773 | -7.87 | -8.64 to -7.11 |
| ITT vs TTT | 596 | 1243 | 10193 | -5.38 | -6.08 to -4.69 |
| TTI vs III | 640 | 1354 | 10038 | -5.93 | -6.66 to -5.21 |
| TTI vs TTT | 276 | 690 | 11066 | -3.44 | -3.95 to -2.94 |

## Resources

Times exclude provisioning and dataset download. Inference includes output logging. Peak GPU memory is PyTorch allocation, not total device usage. Different sessions can vary in speed.

| Combination | Parameters | Load (s) | Prepare (s) | Inference (s) | Peak GiB |
| --- | --- | --- | --- | --- | --- |
| III | 4,022,468,096 | 129.5 | 6.6 | 1366.0 | 7.81 |
| TTT | 4,022,468,096 | 143.7 | 7.8 | 1308.2 | 7.81 |
| ITI | 4,022,468,096 | 244.3 | 8.6 | 1303.6 | 7.81 |
| TIT | 4,022,468,096 | 232.9 | 7.9 | 1130.4 | 7.81 |
| IIT | 4,411,424,256 | 220.3 | 7.8 | 1189.8 | 8.53 |
| TII | 4,411,424,256 | 155.1 | 7.7 | 1165.5 | 8.53 |
| ITT | 4,411,424,256 | 151.4 | 7.8 | 1122.0 | 8.53 |
| TTI | 4,411,424,256 | 227.1 | 7.2 | 1179.9 | 8.53 |

III ran 25 December 2026, 08:19–08:45 UTC, without restart. The Colab balance decreased by 0.52 units. All 12,032 IDs were present exactly once. The identical-weight reload check passed.

TTT ran 25 December 2026, 08:47–09:13 UTC. The identical-weight reload check passed. No restart; the balance decreased by 0.43 units.

ITI ran 25 December 2026, 09:17–09:44 UTC. The hybrid passed the finite-logits check. No restart; the balance decreased by 0.67 units.

TIT ran 25 December 2026, 09:47–10:11 UTC. The hybrid passed the finite-logits check. No restart; the balance decreased by 0.44 units.

IIT ran 25 December 2026, 10:17–10:42 UTC. The finite-logits check passed. No restart; the balance decreased by 0.44 units.

TII ran 25 December 2026, 10:47–11:10 UTC. The finite-logits check passed. No restart; the balance decreased by 0.44 units.

ITT ran 25 December 2026, 11:17–11:39 UTC. The finite-logits check passed. No restart; the balance decreased by 0.44 units.

TTI ran 25 December 2026, 11:47–12:12 UTC. The finite-logits check passed. No restart; the balance decreased by 0.44 units.

## Correct by subject

| Subject | Questions | III | TTT | ITI | TIT | IIT | TII | ITT | TTI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| biology | 717 | 540 | 500 | 458 | 548 | 550 | 540 | 476 | 489 |
| business | 789 | 224 | 227 | 174 | 273 | 241 | 263 | 197 | 183 |
| chemistry | 1132 | 350 | 297 | 258 | 371 | 365 | 346 | 285 | 253 |
| computer science | 410 | 199 | 191 | 161 | 206 | 204 | 212 | 173 | 179 |
| economics | 844 | 486 | 468 | 356 | 519 | 490 | 511 | 378 | 451 |
| engineering | 969 | 382 | 316 | 256 | 414 | 405 | 375 | 306 | 250 |
| health | 818 | 427 | 411 | 300 | 454 | 434 | 443 | 316 | 374 |
| history | 381 | 170 | 159 | 116 | 165 | 170 | 163 | 132 | 144 |
| law | 1101 | 324 | 308 | 254 | 319 | 327 | 324 | 249 | 289 |
| math | 1351 | 411 | 434 | 361 | 481 | 433 | 474 | 375 | 387 |
| other | 924 | 391 | 385 | 308 | 396 | 395 | 390 | 320 | 362 |
| philosophy | 499 | 221 | 196 | 158 | 218 | 218 | 209 | 159 | 183 |
| physics | 1299 | 423 | 393 | 306 | 484 | 454 | 464 | 340 | 341 |
| psychology | 798 | 515 | 478 | 412 | 522 | 515 | 520 | 410 | 464 |

[Protocol](../../docs/experiments/COG-EXP-023-protocol.md) · [Receipts](../../docs/research/evidence/COG-EXP-023-evidence.md#receipts)
