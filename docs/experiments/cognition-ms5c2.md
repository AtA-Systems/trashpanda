# MS5C.2 · Does decaying the learning rate help a longer-trained reader?

Fixed-work optimization diagnostic, not reference qualification. No learned language components, reasoning, swap or reuse of spent observations. Parent [MS5C.1](cognition-ms5c1.md) and [results](../../reports/cognition/ms5c1.md). Preserve its original gates and downstream reservations. No single-assertion extrapolation: too few unused two-person groups for fresh panels matching that gate.

## Frozen design

Six independent fresh categorical cores, paired seeds 18001–18003, each 200,000 updates. Use precisely the MS5C.1 clean 5,000 batches of 24, in order, 40 passes. Same deterministic FP32 settings, loss, clipping and fused AdamW; no optimizer restart. Both schedules use a device scalar at 0.0006 through 50k, starting from initialization, not weight-only resumes. Fixed continues unchanged. For decay, block j = 1…150 of 1,000 updates after 50k uses 0.00006 + 0.00027 × (1 + cos(πj/150)). Check actual device scalar and optimizer counters every 1k, require exact paired weights at every 5k through 50k, and divergence at 55k. Preserve every 5k weight checkpoint and exact validation success masks. No early stopping. One T4 allocation, ≤60 min including transfers and release, ≤2,400 s fitting. Abort on failed integrity, no retries or replacement. Weight snapshots are for inference, not resumption.

[Panel generator](../../scripts/ms5c2_data.py): seeds 19015/19016. Each split contains nine families × 64 comparison pairs and seven familiar families × 128 items. Direct reverses one assertion with a fixed unrelated distractor; no singles. Hold out complete comparison groups from practice and prior evaluation, including the probe and 640 future groups. Familiar tasks are retention, not unseen structures. Exposure means unordered query endpoints previously queried in comparison practice regardless of predicate, direction or answer: neither, one or both members. These strata are observational, not randomized. Clean fields only. Validation and confirmation identities and exposure labels locked before fitting. No confirmation tensors on trainer.

**Primary:** final 200k paired decay minus fixed in number of complete comparison pairs answered correctly (out of 576), per seed and pooled, with broken/fixed counts on identical assignments. Also compare each final to its matched 50k baseline. Report retention separately, direct reversals, indirect cases, individual families, exposure and validation dynamics. No treating starts on shared assignments as independent worlds. Secondary selection per fit from all 40 checks: highest mean of 16 family success fractions, lower mean family NLL, then earliest. Report largest adjacent and peak-to-trough family losses; late stability requires ≤1 percentage point macro range and ≤3 comparison/≤6 retention units per family over last ten checks (155–200k). Sampling is coarser than MS5C.1, not proof of convergence. After locking, verifying durable publication and releasing GPU, one local CPU confirmation (two threads, ≤600 s) of 50k, final and selected, deduplicated per fit. No promotion or architecture claim.

## Portable execution

With original 18B input directory `INPUT`, and `PRACTICE` from [MS5C.1 preparation](cognition-ms5c1-fit.md), in the research environment:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m scripts.ms5c2_prepare INPUT PRACTICE STUDY
# On the authorized T4 only, with source and STUDY/train only
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -B -m scripts.train_ms5c2 STUDY/train STUDY/raw
# On controller after verified transfer
uv run --no-sync python -B -m scripts.ms5c2_report lock STUDY
# After publication, restore verification and release
timeout 600 uv run --no-sync python -B -m scripts.ms5c2_report evaluate STUDY RESULT.json
uv run --no-sync python -B -m scripts.ms5c2_report verify RESULT.json
```

Use new destinations. Freeze hashes of source, protocol, inventory, inputs and training payload before allocation. Study-specific artifacts are private; public verification recomputes scores and selection from masks, not model outputs from weights.
