# 18Z T4 throughput pilot (disposable, no study training)

One T4, one allocation, 1,800 seconds **including release**; no tier change,
restart or training authorization. No study inputs, evaluation, or checkpoints.
Use `scripts/bench_s18z.py` with one pinned plan and a deadline, or invoke it
with one of the modes below for individual reproduction on an authorized T4.
Run the CPU tests `python -m pytest -q tests/test_bench_s18z.py` first.

Compare a round-robin trio (96×2, 224×2, 184×4) with six copies per shape,
using seeds 18001–18003 and 18101–18103. The metric is independent optimizer
updates/second at 16 examples per fit. It is **not** aggregate batches/second.
Each measured window has 216 updates, 72 per shape. The small resident cohort
cycles more often, so this is a speed comparison, not equal final weights.

- `trio`: three resident models, serial eager steps. Repeat at end to check drift.
- `resident`: 18 resident, serial eager. `streams`: 18 independent CUDA streams.
- `batched`: stack six independent states per shape and vmap over lanes, then
  update the three groups in sequence. Sum scalar losses; each lane clips its
  gradient separately. Stacked AdamW moments are per lane; synchronized step
  counters require regrouping at independent stops in any future trainer.
- `graph_trio`: graph replay, serial trio. `graph_batched`: three concurrent
  streams replay six-lane graphs. `graph_streams`: 18 single-model graph streams.

FP32 math attention, deterministic algorithms, AdamW 0.0003, no foreach,
GPU-capturable optimizer for graph cases. All paths omit unused inference-only
routing; CPU tests compare S loss, initialization and gradients to 18Y. Use
random tokens, varying padding, synthetic labels and GPU-resident input ring
(134/30); graph replays include copies into fixed addresses. Not valid semantic
examples. No data staging from CPU, validation, persistence or convergence cost.

Fresh process per mode, six warm-up updates per fit including three replays
where applicable, five synchronized wall-time windows, report median and range.
Sample NVIDIA utilization, power, clock and memory at 500 ms; utilization is
kernel activity, not arithmetic occupancy. Check each cursor and finite state.
Compare lane-zero warm losses/norms to serial (absolute tolerance 0.001); vmap
also requires six-lane vs individual first-update checks per shape (loss/norm
0.001, Adam moments 1e-5/1e-7, worst per-tensor RMS weight delta 3e-5).
No speed recommendation on a failed check. Separate graph replay from batching:
compare fastest all-resident execution against **both** serial eager and serial
graph. A ≥10% gain over the faster trio justifies testing that configuration
with real staging, per-fit schedules, changing active counts and restart replay;
no throughput result by itself authorizes changing the training protocol.
