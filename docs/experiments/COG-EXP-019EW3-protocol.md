# MS5E.W3 · One-shot confirmation execution record

Owner: [COG-EXP-019EW3](../research/record/COG-EXP-019EW3.md)

22 December 2026. This records the separate authorization for the confirmation already specified in the [W3 design](cognition-ms5ew3.md). Preserve the [sampler](cognition-ms5ew3-data.md), [execution configuration](cognition-ms5ew3-run.md), [training record](../../reports/cognition/COG-EXP-019EW3-report.md) and [selection receipt](../../reports/cognition/ms5ew3.json). No new assignments, examples, calibration, checkpoint choice, training or language partner. Data are the project's synthetic anonymous W3 combinations. No external data or services are used as the model's knowledge source.

## Fixed decision

Test starts 18001, 18002 and 18003 at 85,000, 155,000 and 50,000 respectively. Require the original receipt SHA-256 `07d932a338a371c38c893f4e518d682cf31ca6ee229c1e7ac5867707a318766f`, all 41 archive hashes, recomputed selection and exact selected parameter digests before releasing the sealed file. Its SHA-256 is `8a293481387bb0447e78837f2a64b5bd3fa98bb362583815c404eda5912d617f`. Lock sources and inputs and mark the panel spent before transfer. Keep a single exclusive run record. A failure after release leaves the panel spent.

Run the same W3 actual-path evaluator, width 1,024, deterministic FP32 math, one private stream and CUDA graph per frozen specialist on the same T4. All 1,737,120 requests per start, including the 416 bare control requests. No scripted driver. Only grid and actual reply enter the network. Expected fields serve the unchanged loss and scoring code only. Retain every 39-byte trace and the initial-loss measurement. Require exact before/after fingerprints, finite measurements, positive common event overlap and independent replay of discrete scores. Keep all failures. No inference reruns or replacement starts.

Per start require at least 31/32 complete components in **each** of same-object, same-color and absent, separately at least 31/32 on C in each, and 8/8 shared bare groups. Require all three starts; no pooling. Also report common intersections, errors, first actions, arguments, calls, timing and memory. Versions and aliases are dependent; report exhaustive counts on this fixed panel, not an independent-trials interval. The decision is about anonymous combinations only, not whole-triple novelty, general argument formation, convergence, unseen tools or bilingual interchange. Keep the E.2 stop and W3 stability outcomes.

## Run and replay

One new T4, **600 seconds total** from allocation request through verification and release, with teardown beginning by 510 seconds. Controller checks no assignments, successful controller-side storage probe, ownership and deadline; no credentials sent. No retries or extensions. Retrieve and hash-check evidence before release; retain partials on interruption. Controller infrastructure stays private.

With `PYTHONPATH=.:src` use `python -B -m scripts.ms5ew3_confirm prepare TRAIN_ROOT NEW_DIR` to verify the original training archives and lock a worker package. Only after authorization, release the sealed input once, and on the isolated worker run `CUBLAS_WORKSPACE_CONFIG=:4096:8 python -B -m scripts.ms5ew3_confirm run PLAN_SHA256` in the unpacked directory. The worker expects `confirmation.pt`, `selected.pt`, `lock.json` and the pinned source tree. For offline verification only, use `python -B -m scripts.ms5ew3_confirm verify TRACE_ZIP RECEIPT_JSON` with the original repository files. This rebuilds synthetic inputs from the frozen generator, checks tensor digests and reduces stored traces without models, GPU access or reopening the sealed file. The recorded times and losses are measurements, not recomputed from actions.
