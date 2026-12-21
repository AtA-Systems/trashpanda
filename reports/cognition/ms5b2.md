# MS5B.2 · Comparison extraction improved without a clear advantage from seeing chains

**21 December 2026 · Neither arm qualified for the core swap.** [Protocol](../../docs/experiments/cognition-ms5b2.md) · [Readout amendment](../../docs/experiments/cognition-ms5b2-recovery.md) · [Counts and provenance](ms5b2.json) · [Decision 044](../../docs/research/record/COG-J-044.md)

On the three preselected comparison families, whole-passage encoders recovered all facts and the query on **1,099/1,152 (95.40%)** paired readings in B, educated with directed chains, and **1,101/1,152 (95.57%)** in C, educated without them. The original encoders recovered 0/1,152 on these same tests. The two refits show that these controlled premises can be represented without a larger encoder. C represented many same-dimension directed chains without seeing them in training. It had seen the same grammatical roles via inverse wording and cross-dimension comparisons. Neither arm was taught to derive a conclusion.

**B minus C: −0.17 percentage points** (descriptive paired 95% interval −1.48 to +1.13). By start: +0.26, −1.56, +0.78 pp. B alone got 33 paired readings correct; C alone got 35. No clear advantage, not an equivalence result. There are 192 distinct world pairs, not 1,152 independent trials. Resample 64 pairs per family 10,000 times (seed 19004) keeping two languages and three starts together. The interval does not account for new fits, authors or wording.

## Why neither passed

Correct joint extractions out of 64 pairs. Each triplet is starts **18001 / 18002 / 18003**. Bold entries missed a floor. Both members must be right. Direct needs ≥63; the other primary rows need ≥52. The final row is diagnostic only.

| Change | B English | B Spanish | C English | C Spanish |
|---|---|---|---|---|
| Direct reversal | 64 / 64 / 64 | 64 / 64 / **62** | 64 / 64 / **62** | 64 / 64 / **61** |
| Independent edit | 64 / 64 / 63 | 64 / 64 / 54 | 64 / 64 / 62 | 64 / 64 / 62 |
| Decisive edge | 64 / 64 / 64 | 64 / 64 / 56 | 63 / 64 / 62 | 62 / 63 / 62 |
| Reconnect endpoints | 64 / **41** / 63 | 61 / 64 / **49** | 64 / **48** / **41** | 64 / 64 / 62 |
| Mixed dimensions | 64 / 64 / 64 | 64 / 64 / 61 | 64 / 64 / 64 | 63 / 64 / 63 |
| Unfamiliar question | 1 / 0 / 31 | 0 / 0 / 0 | 0 / 0 / 6 | 0 / 0 / 0 |

- **Comparison losses concentrated in reconnection.** This task rewires three comparisons without changing name frequencies. On the three contrast families (decisive edge, reconnect, mixed), the deterministic path rule on predicted fields scored 1,136/1,152 in each arm; it cleared 52/64 in every primary cell. The frozen learned reader scored 0/1,152 against the direct-evidence target in both arms. That target requires abstaining when no direct comparison is supplied. The rule and reader have different targets. There was no newly trained reasoning core.
- **Familiar-task retention failed for English 18003 in both arms.** Allowed net loss: six of 128 per measure. Location polarity joint extraction went from 127 to 119 (B) and 116 (C). C also fell from 127 to 110 on transfer roles, with both generated outputs correct on 114 rather than 123. No other whole-passage retention cells exceeded tolerance. Both arms passed all gates on start 18001; choosing it retrospectively would defeat the reliability check.
- **Question wording remains a separate limit.** On the exploratory alternative template, both Spanish arms recovered 60–64 complete fact pairs per cell but zero complete query pairs. This does not test independently written language.
- **Splitting is no rescue.** Split joint scores rose to 1,150/1,152 (B) and 1,123/1,152 (C) on the contrast families, but dropped to 0/128 on the clue-note family in every cell for both arms. The decision uses whole passages only.

### Post hoc: wrong counts can coexist with usable answers

In English 18002, B's reconnect joint score was 41/64 even though the path rule got 64/64. B preserved every supplied record but added 41 unsupported records across 128 passages. C preserved every record but added 32. Both produced four records on **all 32** three-fact passages worded entirely with *younger*. The surplus included self-comparisons: e.g., a subject was represented as younger than herself. Other failures differed: on Spanish 18003, B missed 23 records in reconnect. One count correction cannot be assumed to solve both. These are observations about particular fits, not evidence of a causal lexical mechanism.

To check the wording slice with retained records, for each arm read `details.en.reconnect[arm]` from `18002.json` in order alongside `scripts.ms5b2_data.panels()['reconnect']`. Select rows whose first gold predicate is `younger` (all three predicates agree). Exclude the query and count nonzero predicates in `grid[:7]`; count self-comparisons where both nonempty endpoint IDs at indices 1 and 4 match. B had 32 such passages, C 31. Do not use this spent slice for confirmation.

## Execution and recovery

One standard Tesla T4 (15,637,086,208 bytes VRAM, peak allocated Torch memory 1,363,759,104 bytes), Torch 2.14.1+cu130, CUDA 13.0. Twelve 368,470-parameter fits, 5,000 updates each, seeds 18001–18003, English and Spanish, arms B/C. Training took 257.90 s; allocation through release 299.90 s (about 0.083 T4-hours, listed rate 1.40 units/hour). Account balance changes are not an isolated cost measure. No restart, accelerator change or additional allocation.

The complete archive transferred and matched its remote SHA-256. A local check then used bare fit IDs as filenames, releasing the T4 before Drive publication and before scoring. [Recorded before readout](../../docs/experiments/cognition-ms5b2-recovery.md): resolve IDs to `.pt`, verify all 12 original files, strict-load, publish and restore the original bundle byte-for-byte. One local two-thread readout on Intel Core i9-10900KF, Python 3.12.3, Torch 2.15.0+cpu and tokenizers 0.23.3 took about 50 seconds, within the unchanged deadline. The readout host differed from plan. All arms and historical references were measured together; no cross-host equality is assumed. No panel had been scored before recovery. All returned scores and decisions were replayed from raw records.

## What changed

The [retrospective MS5B.1 audit](ms5b1-audit.md) found that just 27 of 768 segmented action inputs and none of 768 clue-note inputs failed solely because of exact repetitions. Many surplus records asserted unsupported facts. Neither deleting duplicates nor assuming one fact per sentence would establish faithful extraction. We therefore used **whole-passage inference** as the primary route and changed the education of the comparison encoders, not their architecture.

B and C both saw one to four comparisons per passage. A shared person could occur in either grammatical role, including with inverse wording. Of 10,000 comparison passages, 2,134 in B contained a directed two-hop chain. For example, B could see A > B and B > C while C saw A > B and C > B. Neither received A > C. C had zero directed chains within one dimension after normalizing inverse relations. This is a contrast between training distributions, not a test of a general reasoning algorithm.

Each seed/language pair began with identical B and C weights. The two schedules matched all token multisets, query tensors and predicate sequences; 70,000 non-comparison scenarios were identical to grounded-v2 per fit. Only direct assertion and query fields were targets. No answers, reasoning outputs or cross-component gradients entered training. The unchanged generation-22 reader and decoders measured retention; the path diagnostic was deterministic and separate. The older parents are historical references, not a randomized control for the effects of count variation or refitting.

**Overlap check.** No complete comparison prompt from the new panels appeared in either arm's train stream. Names and isolated assertions could recur. In the 128-item regression panels, exact tokenized passage-plus-question matches to the training stream were 16 polarity, 2 transfer, 0 activity/location, 82 sense, 70 note, 49 day and 34 action in each language and arm. These are familiar-task retention checks, not evidence of novel reading. Unfamiliar wording changed a question template, not the passage style, and used separate worlds.

## Reproduction boundary

Base `68780a107e930848f2e23cf3f4645a4846bc1708` plus the pinned [MS5A](ms5a.md) and [MS5B.1](ms5b1.md) sources. SHA-256 at freeze:

```text
6a54a48b6e3e603cc2e839fd3ba8d5012cabf5a9c4437c972f49685224f45184  scripts/ms5b2_data.py
53e72eeac605df6cf6e56a1999c014d3cb6eb52f097ad450679b9a6789904294  scripts/ms5b2_eval.py
136f6a6a033b7f12735f69907e31082c4380aca7c4029226c1bed18f809b8e7c  scripts/ms5b2_prepare.py
01ecc34c18d1cc797614dc338adfc56b34be655debe986bd7f18c8ad8bc32252  scripts/train_ms5b2.py
4e545bacf0bdc96627e6e4e082ced426e2dc9a8263b91420de41e436b2675978  docs/experiments/cognition-ms5b2.md
```

From a research environment at the repository root, no model access needed:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m pytest -q tests/*ms5*.py
uv run --no-sync python -B -m scripts.ms5b2_report reports/cognition/ms5b2.json
```

`fit` records logical training hashes, paired initialization hashes, terminal hashes, and cumulative [loss, pre-clip gradient norm] means at 250-step intervals. `evaluation.starts[seed].cells[input][family]` records whole and split scores, matched [before, after, broken, fixed] counts and member-level errors. `joint` requires all facts including multiplicity plus the query; `path` runs a rule on predicted fields; `both` requires both generated outputs correct against the **direct** target. `world_differences` sums B−C joint indicators across six readings of each matched world. The public verifier regenerates the panel digest, checks counts and decisions, and reconstructs the paired interval. It does not reproduce model predictions.

With the original retained `fit.json` and raw output directory, run `uv run --no-sync python -B -m scripts.ms5b2_report NEW.json --from-raw FIT.json RAW_DIR` to regenerate the extract. Private artifacts are not distributed. See the [protocol](../../docs/experiments/cognition-ms5b2.md) for separately authorized reproduction; do not reuse this allocation or score these worlds to choose future fits.
