# MS5B.2B · Does continued optimization stabilize comparison reading?

**COG-RQ-019 · 21 December 2026 · Frozen before the single training run.** [Motivation](../research/record/COG-J-045.md) · [Parent](cognition-ms5b2.md) · [Earlier plateau protocol](cognition-18z.md).

## Intervention and budget

Use C to preserve the absence of same-dimension directed two-hop chains in education. This is not another B/C comparison. Reinitialize the six categorical 18B language encoders at starts 18001–18003, EN/ES, from the same initial states as C. Original training did not save AdamW state. Reproduce the first 5,000 updates rather than resetting the optimizer on fitted weights; compare all parameter tensors at that point with C and disclose mismatches. Duration contrasts use the new run internally even if the historical replay is not bit-identical.

Use the exact [C stream](../../scripts/ms5b2_prepare.py) ten times in order (seed 19003, batch 16), not ten draws from the distribution. The only change to fitting is additional updates. Same learning rate 0.0006, fused AdamW, gradient clipping, FP32 deterministic CUDA graphs, field targets and optimizer throughout. Retain all 50 checkpoints per encoder, every 1,000 updates. No validation gradients, averaging, early exit, LR change, new data, language partner changes or core training. This tests more optimization of the same examples, not increased diversity. Training loss and pre-clip gradient norms are cumulative means.

One Tesla T4, at most 60 minutes including transfers, at most 40 minutes fitting. Stop on nonfinite, integrity, allocation, transfer or deadline failure; no automatic retry, resume, replacement or incomplete pass. Sole durable training boundary is the full trajectory, delivered in immutable shards. These are inference weights, not resumable optimizer checkpoints. Verify every checkpoint and publish via controller before release and confirmation. Keep all failure receipts. No Drive mount or authentication material on worker. One local CPU confirmation after release (two Torch threads, 10-minute cap). No further allocation.

## Selection independent of confirmation

[Panels](../../scripts/ms5b2b_data.py), seed 19007: disjoint fresh validation and confirmation sets, each with the five MS5B.2 primary families plus a matched wording check (64 pairs per family) and seven familiar families (128 rows each, offset 390070 onward). Comparison people sets exclude earlier MS5 comparison groups including B.2A and C training. Retention prompts exclude earlier scored prompts, but can overlap training. Wording pairs: A>B, B>E, D>C stated first as all-younger, then equivalent all-older, same sentence order and older query A versus C. Individual names, frames and assertions recur. SHA-256 of sorted-key JSON: validation `16885c293da9f4d42aae61ebee05faa2ebe9938cd3a8665ddfbf818170830d9b`, confirmation `92e4eff953fa37842c6cdfe7a707667f1ca918e121d9b0feac632c325f21ae43`. Only validation tensors accompany training.

Every 1k score each fit separately on **macro joint exact**: equal mean of 13 family proportions, complete unordered facts with multiplicity and exact query; require both pair members on all six comparison families. Record masked field NLL averaged equally over families, and separate wording exact and overcounts in younger, older order. [Select](../../scripts/ms5b2b_report.py) per fit among 5k–50k inclusive by highest raw score, then lowest NLL, then earliest. Lock selections before reading confirmation outcomes.

Independent diagnostic, not a stopping rule: initialize the reference to the trailing three-check mean at 5k. Reset reference and patience only at cumulative improvement of at least 0.5 percentage points over reference. Record first 15 stale checks and subsequent resets. At 50k fewer than 15 stale checks means **step-censored**, not plateau. Require separately for **stability** over 41k–50k a macro range ≤1 point and each family range ≤3 pairs or ≤6 retention rows. Report stable plateaus, unstable plateaus and censoring per fit. Neither plateau nor passing a screen proves optimality. No inference about architecture from a censored fit.

## Confirmation and interpretation

[Whole-passage CPU reader](../../scripts/ms5b2b_eval.py), original frozen parents and all three checkpoint policies. Use the [MS5B.2 thresholds](cognition-ms5b2.md) unchanged: every input language/start needs ≥52/64 on paired joint and path separately in each primary family, ≥63 joint on direct, and ≤6/128 net losses against original on each retention family for joint, generated EN, ES and both separately. Additionally require wording joint ≥52/64. Record individual younger/older errors. Both output languages from one core call. The deficient comparison reader is not qualified by these gates.

Primary duration contrast: 50k minus 5k macro joint exact, equal weight across the six fits. Secondary: selected minus 5k and selected minus 50k. Report per fit, family, paired breaks/fixes and all gates. Descriptive paired 95% percentile intervals over 10,000 draws of 64 shared assignments per comparison family (Random 19008), preserving start/language dependence; comparison-only macro, not an interval on retention or training randomness. **Selected** is the predeclared candidate for progression, not whichever policy wins confirmation. No mixing policies after seeing outcomes. If it fails any gate, no direct-reader training. Even a full pass only warrants a separate proposal. Report any tradeoff between validation, confirmation and training loss; distinguish delayed improvement, transient gains, late regression and persistent errors rather than imposing one cause on every fit.

## Replication

From the repository root, use the [parent preparation](cognition-ms5b2.md) and its verified manifest and tokenizer. `PARENTS` contains the original manifest and six frozen C weights. Only run under a new allocation authorization, with fresh directories:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
uv run --no-sync python -B -m scripts.train_ms5b2b prepare "$INPUT" "$MONITOR"
cp "$MONITOR"/{panels.json,monitor.pt} "$TRAIN/"
uv run --no-sync python -B -m scripts.train_ms5b2b run "$TRAIN" "$RAW"
uv run --no-sync python -B -m scripts.ms5b2b_report "$PARENTS" "$MONITOR" "$RAW" "$WEIGHTS"
# Preserve and verify the complete trajectory before confirmation.
uv run --no-sync python -B -m scripts.ms5b2b_eval "$INPUT" "$WEIGHTS" "$OUT"
uv run --no-sync python -B -m scripts.ms5b2b_eval --replay "$OUT"
```
