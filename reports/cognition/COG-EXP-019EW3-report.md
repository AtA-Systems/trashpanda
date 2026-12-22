# MS5E.W3 · Parallel training for one known lookup tool

Owner: [COG-EXP-019EW3](../../docs/research/record/COG-EXP-019EW3.md)

22 December 2026 · [Protocol](../../docs/experiments/cognition-ms5ew3.md) · [Practice and grouping](../../docs/experiments/cognition-ms5ew3-data.md) · [Execution lock](../../docs/experiments/cognition-ms5ew3-run.md) · [All results and selected hashes](ms5ew3.json)

**All three independently trained cores completed every validation group at 50,000 steps, at 200,000 steps and at their selected checkpoints. Only two met the late stability criterion.** The inputs were anonymous categorical records, not text. Confirmation remains sealed. This does not qualify bilingual interchange, reopen the [failed language gate](ms5e2-language.md) or demonstrate a general ability to construct arguments for other tools.

## What the cores did

The same complete groups passed in all three starts at each of those three comparisons: 32/32 same-object, 32/32 same-color, 32/32 absent and 8/8 shared bare controls. The C exclusion tests separately passed 32/32 in each non-bare family. Per start at each comparison, 131,072 requests finished immediately and 1,606,048 dispatched the correct key, yielding 1,524,096 hits and 81,952 misses. All 1,737,120 requests finished correctly, including wrong-key returns. The executor followed the proposed action, not the training target. Copying the query key suffices here; the learned distinction is when to call and how to use the reply.

Each component requires every alias, layout, edit and store version. The 96 non-bare validation components are distinct from education after ignoring handle names and fact order. The underlying triples may recur with other rooms. The eight bare controls are shared, not novel. Repeated requests and repeated checkpoints are not independent samples.

| Start | Selected update | Perfect validations | Last ten: macro range | Stable |
|---|---:|---:|---:|---|
| 18001 | 85,000 | 39/40 | 0 pp | Yes |
| 18002 | 155,000 | 40/40 | 0 pp | Yes |
| 18003 | 50,000 | 37/40 | 23.4375 pp | No |

Each start used the same fixed practice stream but separate weights, gradients and AdamW state. Selection maximized the equal-family complete fraction, then minimized measured initial loss over 147,488 distinct literal initial wires, then preferred the earliest step. All three selected losses rounded to zero in the recorded computation; this does not imply certainty. No start was dropped. Selection is not confirmation, and stability is not convergence.

## Failures retained

- **18001 at 55,000:** 31/32 same-object. In 336 B requests the core finished instead of making a required call. All groups passed at 60,000.
- **18003 at 120,000 and 125,000:** 31/32 same-color each time. Respectively 24 and 8 hit responses were answered with conflict incorrectly. At 120,000 these included 16 C errors.
- **18003 at 155,000:** 18/32 same-object and 16/32 same-color, including the same counts on C. The core chose every first action and lookup argument correctly but gave 12,784 wrong terminal answers: 256 immediate and 12,528 after hits. Only 0.74% of requests failed, yet 30 components failed. All groups passed again at 160,000 and thereafter. A final-only score would hide this regression.

## Execution and verification

One Tesla T4, 15,637,086,208 bytes, Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, NumPy 2.4.6. Deterministic FP32 math attention, TF32 disabled. Three 294,008-parameter starts, batch 24 each, 200,000 updates each, full validation every 5,000 at width 1,024. Data seed 18003. No interrupted rounds, retries, replacement starts or extensions.

- **Preflight:** six simultaneous actual/control streams, 181.604 s wall, 180.110 s common event window. Each untrained start completed zero correct requests; each scripted control completed all 1,737,120. Reordering, renaming and isolation checks passed. Disposable eager/graph and restored continuation checks matched exactly; 1,000 concurrent updates per copy took 2.452 s. Originals unchanged.
- **Training rounds:** 501.732 s in parallel updates, 3,709.918 s in validation, 4,861.691 s including scoring, archiving and acknowledgements. Minimum summed training stream duration divided by union span was 2.996 over 40 rounds. This measures overlapping work in flight, not simultaneous kernel residency. Peak PyTorch allocation 929,003,008 bytes.
- **Allocation:** 11:17:33 AM–12:42:31 PM Chicago time (CST), 5,098.358 s of 10,800 s including setup, transfers and verified release. Balance readings 792.54 before and 790.78 after; zero active assignments afterward. Balance change is not a billing audit.
- **Custody:** controller retained all 41 acknowledged archives, including step zero. All sizes and digests matched the transfer events and receipts. The [offline verifier](../../scripts/ms5ew3_report.py) checked archived weights and optimizer boundaries, re-scored discrete traces and locked all 120 snapshots and three selections. It does not recompute neural logits or tie losses. Raw archives and checkpoints are retained outside version control. No confirmation input was sent to the worker or used in selection.

Execution plan `648ff8d1a96f555ab393432655265fc1a33374351898265a35801d05fd9c74a2`; worker payload `f57ae611ce1a7721dc5d312f0c26df2b983872fd19182c570ac583f7a159edc8`; report file SHA-256 `07d932a338a371c38c893f4e518d682cf31ca6ee229c1e7ac5867707a318766f`. With the retained inputs and archives, run `PYTHONPATH=.:src python -B -m scripts.ms5ew3_report runs/ms5ew3 reports/cognition/ms5ew3.json` to compare the reduction against the locked result.
