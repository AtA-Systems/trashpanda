# AIME 2025 on one Tesla T4

Owner: [COG-EXP-022](../../docs/research/record/COG-EXP-022.md)

**Neither swap beat the intact Instruct control (30.0%).** The Instruct middle inside Thinking scored 20.0%; the reverse scored 3.3%. Instruct returned nine valid boxed answers, all correct. Thinking reached the token limit on all 30 questions without a parseable answer. The difference measures answer delivery under this limit, not reasoning ability in isolation. No architectural advantage has been demonstrated.

## Accuracy

Letters identify the input blocks, middle blocks and output blocks in order. I = Qwen3-4B-Instruct-2507; T = Qwen3-4B-Thinking-2507. Each question gets one greedy response with at most 4,096 new tokens. Invalid responses count as wrong. The last two columns are nearest strict neighbors in the [published panel](../../docs/research/evidence/COG-EXP-022-evidence.md#published-comparison-panel), not matched trials or global ranks. The same Instruct model's published 47.4% is not a replication target under this decoding budget.

| Combination | Correct | Valid but wrong | Invalid | At cap | Invalid at cap | Published below | Published above |
| --- | --- | --- | --- | --- | --- | --- | --- |
| III | 9/30 (30.0%) | 0 | 21 | 21 | 21 | DeepSeek-R1-Distill-Llama-8B (27.8%) | Qwen3-1.7B thinking (36.8%) |
| TTT | 0/30 (0.0%) | 0 | 30 | 30 | 30 | — | Qwen2.5-1.5B-Instruct (0.4%) |
| ITI | 1/30 (3.3%) | 0 | 29 | 29 | 29 | Llama-3.1-8B-Instruct (2.7%) | Qwen2.5-3B-Instruct (4.2%) |
| TIT | 6/30 (20.0%) | 1 | 23 | 22 | 22 | Qwen3 non-thinking 4B (19.1%) | Qwen3 non-thinking 8B (20.9%) |

## Paired comparisons

Instruct won nine questions, lost none and tied on 21 failures against Thinking. The difference was +30.0 percentage points (95% paired item bootstrap interval +13.3 to +46.7). The interval describes question variability only. Thinking's published 81.3% used a different evaluation setup; this screen does not test its performance with extended reasoning.

ITI solved one question that III also solved. Against III it won 0, lost 8 and tied 22 (−26.7 percentage points, 95% paired interval −43.3 to −13.3). Against TTT it won 1, lost 0 and tied 29 (+3.3 points, interval 0.0 to +10.0). No question required the hybrid to obtain a correct answer. Peak memory matched III; the 13-second generation difference on separate runs does not establish a speed advantage.

TIT won 6, lost 0 and tied 24 against TTT (+20.0 points, 95% paired interval +6.7 to +33.3). Against III it won 0, lost 3 and tied 27 (−10.0 points, interval −23.3 to 0.0). All six successes were already solved by intact Instruct. One invalid response ended below the token cap. Neither hybrid reduced parameter count or peak memory.

## Cost and execution

| Combination | Parameters | Load and probe (s) | Generation and parsing (s) | Peak allocated GPU memory (GiB) |
| --- | --- | --- | --- | --- |
| III | 4,022,468,096 | 116.9 | 3840.9 | 11.98 |
| TTT | 4,022,468,096 | 148.7 | 3716.9 | 11.98 |
| ITI | 4,022,468,096 | 203.6 | 3827.9 | 11.98 |
| TIT | 4,022,468,096 | 203.4 | 3960.2 | 11.98 |

III ran 25 December 2026, 03:19–04:26 UTC including provisioning. The reload probe matched exactly. PyTorch logged recoverable allocation warnings; no batch size change, lost outputs or restart. Colab balance decreased by 1.39 compute units across the run. Timing columns exclude environment setup. Peak allocation excludes memory reserved but unused by PyTorch.

TTT ran 25 December 2026, 04:27–05:33 UTC including provisioning. The reload probe matched exactly. Allocation warnings again resolved without intervention. The balance decreased by 1.42 compute units. No restarts or batch changes.

ITI ran 25 December 2026, 05:37–06:46 UTC including provisioning. The hybrid passed the finite-logits probe. Allocation warnings resolved without restart or batch changes. The balance decreased by 1.43 compute units.

TIT attempt 2 ran 25 December 2026, 07:08–08:18 UTC. A fresh process repeated setup and started from question one under the same limits after the interruption below. The finite-logits probe passed. Allocation warnings resolved without changing batch size. Balance decreased by 1.64 compute units.

[Protocol](../../docs/experiments/COG-EXP-022-protocol.md) · [Replay and receipts](../../docs/research/evidence/COG-EXP-022-evidence.md#receipts)

## Interrupted attempts

**TIT attempt 1 — no score.** On 25 December 2026 at 06:48 UTC, Thinking input and output blocks with the Instruct middle loaded on a T4 in 156.0 seconds. The host reported the controller job killed at 06:58, before the first batch returned. At 07:07 the VM had no worker, GPU process or persisted output. The runtime was released and zero assignments verified. Balance decreased by 0.32 units. Allocation warnings occurred, but the cause of termination is unknown. Zero rows survived; no checkpoint or partial score can be used. Count this as one of the eight allowed runs. A fresh attempt with a controller independent of the chat job lifetime will retain the same model, task and limits.
