# One-pass FP32 specialization at a matched trainable count

Owner: [COG-EXP-055](../research/record/COG-EXP-055.md)

## Question and scope

Can direct updates improve held-out coding reference likelihood with less damage to English and reasoning than matched controls? This study trains five endpoints from fresh stock, **not** from the 053 pilot. It does not generate code or license a scale-up. Retain both checkpoints of every successful arm, regardless of its diagnostics. Register execution and precision comparisons separately; no selection on evaluation answers.

## Frozen conditions

Use the [training runner](../../scripts/ms8_train55.py) with the pinned [053 FP32 donor and optimizer environment](COG-EXP-053-protocol.md). Sequential order below. One T4, eager FP32, deterministic algorithms, TF32 off, eval mode with gradients, seed 42, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, no dropout. One item per step, teacher-forced mean assistant cross entropy including EOS; AdamW 0.00005 with default betas and epsilon, weight decay 0.01 and global trainable gradient norm clipping at 1. Both direct and additive methods use 2,903,040 trainable scalars. Equal learning rates and counts do not imply equal function changes or individually optimal tuning.

| Arm | Intervention |
|---|---|
| refined | [054 selection](../../reports/cognition/COG-EXP-054-paired.json), 1,080 global channels in 22 layers |
| matched | 054 disjoint random control with the same per-layer counts |
| target | [052 selection](../../reports/cognition/COG-EXP-052-paired.json), 45 channels in each of 24 layers |
| random | 052 disjoint random control with the same uniform counts |
| lora | [Rank seven, alpha seven](../../scripts/ms8_lora55.py) on all 72 MLP matrices; Kaiming-uniform A, zero B, additive contribution, original parameters frozen |

Direct arms update existing gate and up rows and down columns with [053's editor](../../scripts/ms8_dense_edit.py), never mask or replace the forward contributions. No weight change outside these slices is allowed. The two random masks are disjoint from their respective selections, not necessarily from each other. Use the same 45 stock probe measurements per arm as an identity gate; no retraining of stock.

## Data

The source of truth is `lessons()` and `pairs()` in the runner. Train once on **256 distinct tasks**. For 160 single-function debugging prompts, supply specification, starter and first visible check; supervise one fenced complete function. Mix 96 [047 issues](../../scripts/ms8_wide.py), one lead each alternating plain and negative, with two fenced modules. Seeded Python shuffle after construction; fixed early boundary at 64, final at 256. Exclude all 032 training fixtures, all prior diagnostics and execution panels. No replay of early examples or changes based on early loss.

Original candidate lessons were authored separately from the new repair panel. Before freezing, inspection found close analogues despite differing wording, including the same delimiter-escape algorithm with a different escape character. Exclude twelve candidates listed in the runner and use twelve newly authored unrelated examples. This curation uses task descriptions, not generated outcomes. The repair panel was independently authored but its descriptions informed exclusions; it is not a blinded external benchmark. Additional concept overlap, particularly with public tasks and common infrastructure, cannot be ruled out. Validate starters and references in isolated WASI, never execute candidate Python on the host.

Ordered JSON SHA-256 `8e25e87b9a1be4612c5b0ff8fdb351e2907f89f0f7e8670ef87ea4e345b0f7fc`. Pinned tokenizer: 16,390 positions and 4,324 supervised tokens at 64; 65,658 positions and 17,539 supervised tokens at 256. No normalized exact matches between the final single-function specifications or two-file requests and fresh repair specifications, HumanEval docstrings (prompt fallback), 046 requests or 054 prompts. Normalization lowercases and joins ASCII alphanumeric runs with spaces. Maximum word-set Jaccard by respective panel: 0.2813, 0.3571, 0.4574 and 0.5730. Shared two-file instructions contribute to similarity.

## Evaluation and verification

Record per-example training losses, actual input and assistant lengths, worker and update time, peak allocation and changes in trainables. For stock, 64 and 256 report [052 reference NLL](COG-EXP-052-protocol.md) on code (12 paired issue means), translation and facts, English and reasoning. Lower is better. Compare primarily refined versus matched at 256; a directional signal requires lower coding NLL than both matched and stock, with neither English nor reasoning worse than matched. Secondary: target versus random under the same rule; each direct arm versus LoRA and stock; contrast 256 versus 64 on the **same** probes, not unrelated training items. Give paired coding signs. Treat translation/fact losses as costs, not wins. One seed, inspected references and short retention prompts are exploratory. No program pass claims.

From repository root call `scripts.ms8_train55.run(directory, checkpoint, arm)` with a fresh Path. At steps 64 and 256 flatten each ordered record's value and two moments and split into four equal FP32 chunks; each shard also binds step, order, mask and history. Reconstruct scalar AdamW steps at the common verified boundary. Callback receives a closed `directory/STEP/partN.pt`, stores off-machine and returns verified retrieved bytes before proceeding. Retain both verified generations on independent controller storage. Require all eight matching shards, unchanged frozen parameter digest, nonzero change in every trainable slice, zero-edit identity and exact checkpoint and probe restoration. Save returned mapping as `result.json`; after release run `OMP_NUM_THREADS=1 python -m scripts.ms8_train55 DIRECTORY ARM` against the archived tree. Check input lengths against independent tokenizer replay and the complete history against both generations. Publish only numeric and hash receipts; never release raw weights or private storage identifiers.

One attempt per arm, 60 minutes each including a final five-minute reserve for release and verification. Noninteractive storage probe and no other sessions before allocation, with full time remaining before 9:17 PM CST on 27 December 2026. On failure stop and publish the attempt, with no retries or backfill under this protocol. Verify, publish and report each arm before starting the next.
