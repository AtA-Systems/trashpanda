# MS5E.W1 · Specialist correctness and CPU cost

**Correctness checks passed. The CPU schedule exceeded its cost threshold.** Three untrained 294,008-parameter specialists completed the 44.502-second preflight. The projected cost of one validation snapshot was **1,108–1,123 seconds** versus a 300-second screen. Stop before training. This is not evidence of learned tool use or bilingual interchange.

[Protocol and limits](../../docs/experiments/cognition-ms5ew1.md) · [Core](../../src/trashpanda/cognition/tool_core.py) · [Sandbox](../../scripts/ms5ew_sandbox.py) · [Collector](../../scripts/ms5ew_preflight.py) · [Counts](ms5ew1.json) · [Observations](ms5ew1.json.gz) · [Offline verifier](../../scripts/ms5ew_verify.py)

## What ran

One public anonymous [W0](ms5ew-capacity.md) timing example per family, with **every** local edit, orientation, role, order and store version prescribed for that example. Per start: 4,768 same-object, 4,768 same-color, 4,032 absent and 13 bare requests, totaling 13,581 in each of two separate streams. No future assignment, training, validation selection, language forward or GPU. No new language quartet spent. The original [language failure](ms5e2-language.md) stands.

The new core accepts categorical events and explicit initial/hit/miss state. Object identity enters only by equality and copying, not a learned column. A lookup decision can still be invalid; the harness does not fill in the key. These are isolated test coordinates, not production object meanings. The E.1 runtime and qualified partners were not modified.

**Actual actions.** Each untrained start made 13,581 first calls and zero valid dispatches. Start 18001 had 13,568 invalid terminal answers and 13 invalid lookups; 18002 and 18003 each had 13,581 invalid answers. All rejections were kept. Their 3.64–3.89 s timings are not useful estimates of a trained two-turn workload. No learning took place, and the fact that the untrained models never reached a real second turn says nothing about learnability.

**Scripted workload control.** An independent policy read the same event wire, executed its own actions against each request's source, and reached all 12,557 required lookups and 26,138 logical calls per start. The network processed each corresponding state and its separate proposals were logged, not used to route this stream. All 13,581 scripted traces per start matched the specified responses, arguments, costs and terminal answers. Those successes belong to the control, **not** the model. The two streams cover different behavior, not interchangeable accuracy scores.

## Timing and decision

| Start | Actual (s) | Control (s) | Of which network + decision (s) | Projected control per snapshot (s) | Projected network + decision (s) |
|---|---:|---:|---:|---:|---:|
| 18001 | 3.843 | 8.746 | 5.535 | 1,116.6 | 706.0 |
| 18002 | 3.637 | 8.794 | 5.514 | 1,123.0 | 703.4 |
| 18003 | 3.890 | 8.681 | 5.503 | 1,108.4 | 702.0 |

Each control ran 27,392 physical lanes including padding; each actual stream ran 13,696. Project each non-bare family time × 128 and bare × 32, retaining all aliases. One projected snapshot has 1,737,120 requests, 3,343,168 logical calls and 3,493,888 physical lanes with these block boundaries. Forty validations per start would take **37.20 CPU wall hours** across the three starts, including scripted work; the network and decision portion alone projects to **23.46 hours**. These are extrapolations, not a full schedule run or a lower bound. The 300 s threshold would correspond to ten hours. Estimates exclude training, confirmation, source preparation, durable writes and setup. Single measurements, fixed order, untrained action mix, reference overhead and hardware limit generalization. No full schedule or other device is cleared by this screen.

**Recommendation.** Keep the full evidence and score rules. Before considering a fit, review a separate cost-capped throughput proposal. Prioritize the neural execution path: even removing all other measured work on this CPU would not meet the screen at these rates. If considering a GPU, verify parity, deterministic behavior and actual costs on that device before extrapolating. Do not drop crossings, skip versions, reuse hidden results or change checkpoint selection implicitly. No further allocation is authorized.

## Integrity and limits

A development check found raw FP32 batch-size effects. The locked inference API always uses 64 lanes, including isolated and partial batches. It pads with blanks, not cached requests. No tolerance or rounding was introduced. Per start, 28 representative requests covered the family/version kinds and yielded 52 initial and returned inputs. Their logits and field IDs matched isolated versus interleaved and reversed execution byte-for-byte. Consistent object reversal preserved logits and renamed copied IDs. Scalar E.1 execution agreed with the restricted batched harness for the 28 controls in both modes. This is not a general equivalence proof or a replacement for E.1. The [synthetic checks](../../tests/test_ms5ew_preflight.py) and [head tests](../../tests/test_tool_core.py) exercise rejection, tie-breaking, repeated calls and malformed fields.

All three before/after weight hashes matched. The offline verifier checked all 24 block logs and three seed logs against the archive, verified the lock and start marker, and reconstructed the E.1 transport for every recorded action sequence in both modes. It does not recreate neural outputs or count replay calls as observations. [Archive tests](../../tests/test_replay_ms5ew1.py) also compare recorded proposals for identical visible inputs across versions and both drivers.

## Reproduction

22 December 2026, local Intel Core i9-10900KF x86_64, Python 3.12.3, Torch 2.15.0+cpu, FP32, one intra/inter-op thread, deterministic algorithms, attention fast path off. Fresh initializations 18001–18003. Peak process RSS **463.78 MiB** versus 1,536 MiB; 44.502 s versus 240 s including isolation and block/seed writes but excluding setup, final compression and replay. No retries or recovery. The short preflight budget and the **failed projected validation budget** are separate.

- Freeze `bfa7f01fdc59c88ed3cb41aaeab1ee127698880c4995bcb3b35de0f9e8ef71fa`
- Raw SHA-256 `1fee6be3fb954d1fa365a9252b975c0909fb88879c50af60421fd98b51c352eb`
- Counts SHA-256 `7eeddab599ab7b3f54b79a41cc25162cf11a8a4e7375fadbfea13d0c156ef44c`

From the repository root with project dependencies, no model checkpoints or local controller:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m scripts.ms5ew_verify reports/cognition/ms5ew1.json.gz reports/cognition/ms5ew1.json
```
