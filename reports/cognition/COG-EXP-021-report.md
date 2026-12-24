# MS7 · When should the Wikipedia assistant search?

[Study](../../docs/research/record/COG-EXP-021.md) · [Protocol](../../docs/experiments/COG-EXP-021-protocol.md) · [Counts and costs](COG-EXP-021-assessment.json) · [Recountable traces](COG-EXP-021-traces.jsonl) · [Colab examples](../../examples/README.md)

**Use full-question BM25 and MiniLM for this offline workload.** The simplest search policy solved 313/384 cases. The pretrained specialist solved 249, saving 183 searches but missing 89 of 96 necessary searches when the supplied passage was about the right subject but did not answer the question. If a trusted source has already identified the right passage, direct MiniLM extraction was best on that condition (87/96), without any search.

## Four views of each question

Each cell is out of 96. The first three columns require the correct source and an exact answer range. Absent requires no quote after removing the only labelled support; errors do not count. All four counts questions solved in every condition. The balanced total is a comparison for this mixture, not a forecast of user traffic. A question with no context always triggers search. Always-search ignores local prose, so its first three columns repeat the same behavior, not independent replications.

| Reader and policy | Helpful local | No local | Misleading local | Absent | Total /384 | All four | Both revisions /6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniLM · BM25 | 80 | 80 | 80 | 73 | 313 | 62 | 5 |
| MiniLM · scalar | 84 | 28 | 0 | 84 | 196 | 0 | 0 |
| MiniLM · native ranker | 85 | 80 | 25 | 84 | 274 | 25 | 3 |
| MiniLM · pretrained 11 | 86 | 83 | 5 | 75 | 249 | 5 | 5 |
| MiniLM · random 11 | 82 | 74 | 16 | 74 | 246 | 11 | 4 |
| MiniLM · random 23 | 85 | 77 | 16 | 74 | 252 | 12 | 4 |
| DensePhrases · BM25 | 78 | 78 | 78 | 0 | 234 | 0 | 5 |
| DensePhrases · scalar | 83 | 28 | 0 | 10 | 121 | 0 | 0 |
| DensePhrases · native ranker | 84 | 78 | 23 | 61 | 246 | 23 | 3 |
| DensePhrases · pretrained 11 | 85 | 81 | 5 | 4 | 175 | 2 | 5 |
| DensePhrases · random 11 | 81 | 73 | 17 | 8 | 179 | 6 | 4 |
| DensePhrases · random 23 | 84 | 76 | 17 | 3 | 180 | 1 | 4 |

**Routing versus reading.** On no-local questions, FTS5 found support first on 88/96 and in the first five on 96/96. Pretrained 11 selected the right source 91 times, producing 83 exact MiniLM quotes. The three-answer gain over BM25 is descriptive. Its larger loss occurred before selection: all seven searches it made from misleading local passages selected support, but it accepted the other 89 passages. MiniLM gave 21 unsupported quotes and 68 refusals on that condition. The 88/128 search count on reviewed development distractors did not transfer to the new same-article paragraphs. This is consistent with mistaking topic relevance for sufficiency; the panel does not identify the cause. Antigravity independently reviewed the aggregate counts and agreed with the limited routing interpretation.

**Abstention and swaps.** Direct reads of helpful/misleading passages yielded 87 exact / 22 unsupported MiniLM quotes versus 86 / 96 for DensePhrases. With support removed, pretrained 11 itself declined only four times. MiniLM supplied 71 further refusals and 21 unsupported quotes; DensePhrases supplied no refusals and 92 unsupported quotes. The native ranker was more conservative, declining 61 times without support. DensePhrases always proposes a span if called. Neither valid offsets nor the absence of a quote verifies a fact.

**Paired outcomes.** Compared by number of views solved per question, pretrained 11 + MiniLM beat BM25 + MiniLM on 8 questions, lost on 74 and tied on 14. Mean difference −0.67 views per question (95% paired bootstrap −0.81 to −0.50). With DensePhrases, native versus BM25 won/lost/tied 39/31/26 (+0.125, interval −0.073 to +0.333). These descriptive intervals resample the 96 subjects 10,000 times, seed 11; they are not population guarantees or adjusted for multiple comparisons. The receipt includes all pairings and swaps.

## Resources and trade-offs

One Linux CPU thread per sequential process, Python 3.12, no GPU or network for scoring. Columns below cover the main 384 cases per reader; calls are logical, not billed web requests. Timings are median / empirical 95th percentile milliseconds on paths without a reader cache hit (including routes ending without a read). They add measured routing and fresh reader times, not wall-clock measurements of a combined service. Shuffled reuse leaves different path mixtures; frequent declines can lower medians. Compare costs by stage rather than ranking these as equivalent workloads.

| Policy | Searches helpful / misleading | Search / read calls | Selected support after mandatory search /96 | MiniLM ms | DensePhrases ms | Uncached n |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 96 / 96 | 384 / 384 | 88 | 54 / 97 | 311 / 443 | 34 |
| Scalar | 3 / 2 | 197 / 371 | 28 | 66 / 94 | 334 / 444 | 97 |
| Native | 2 / 31 | 225 / 315 | 88 | 21 / 89 | 21 / 398 | 97 |
| Pretrained 11 | 2 / 7 | 201 / 380 | 91 | 65 / 113 | 316 / 466 | 40 |
| Random 11 | 11 / 21 | 224 / 374 | 83 | 68 / 109 | 295 / 485 | 47 |
| Random 23 | 17 / 20 | 229 / 381 | 86 | 72 / 116 | 336 / 453 | 42 |

The 356,352-byte index took about 5–6 ms to build after extraction. Removing or changing a passage required rebuilding the store outside request timing. Routing process peak RSS was 305,300 KiB for BM25 (shared Python/Torch harness), 305,400 scalar, 438,396 native and 355,316–355,944 for the specialist runs. Policy loads were under 1 ms for BM25, 55 ms scalar, 2.03 s native, 0.21–0.27 s specialist. Their selected artifacts were respectively 0 bytes, 34,596 bytes, 17.55 MB and 59.98 MB; SDK files include optimizer state, unlike the native weights. The shared tokenizer is additional. [Fitting cost](#training-a-wikipedia-evidence-selector) is separate; [scalar fitting and native calibration](COG-EXP-021-controls.json) together with preparation took 23.4 seconds locally.

MiniLM / DensePhrases files totaled 133.70 / 1,300.21 MB, loads took 2.15 / 6.35 s, and whole reader process peak RSS was 662,896 / 1,869,768 KiB. These are separate processes, not simultaneous resident memory. Each processed 2,532 logical outcomes with 278 distinct fresh extractions. Memoization used only reader identity, exact text and question; source metadata was rebound each time. 4,002 logical quotes matched their source hashes and offsets. Eighty additional non-labelled question/passage pairs selected across policies were blindly reviewed; none supplied an alternative answer. No integration errors, live requests or test-time training.

## What was measured

[Panel](COG-EXP-021-panel.json) frozen at `c890cb6`, assessment runner and controls `f7cc9e8`. Pinned [Wikimedia Structured Wikipedia](https://huggingface.co/datasets/wikimedia/structured-wikipedia/tree/693ec78d0facb1bda16ed3356728f184cf2c4c83) shard 85, 60,449,470 bytes. English Wikipedia contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Selected verbatim section paragraphs; the manifest links articles, revision IDs, timestamps and history attribution. Store contents are 96 pairs of paragraphs plus 200 background articles. The answer key is not passed to policies or readers. Article title is available to routing, not prepended for the reader. Each question was written after viewing the source. This small, deliberately answerable collection favors lexical matching. Its results are not Wikipedia-wide recall.

The question mix is 32 names, 32 dates and 32 quantities, with 45 reviewer-identified same-type distractors. Independent model reviewers checked roles and exact spans, agreeing on 12/12 shared initial pass decisions. We replaced potential subject overlaps and ambiguous distractors before scoring. Normalized subjects and text anchors were screened against preparation splits. Related mentions, alias matches outside these checks and pretraining exposure cannot be excluded. No human adjudication. Six additional earlier-revision searches tested literal version following. One old text gives an impossible 140% area; it is evidence of source error, not a valid geographic claim. The opening-name spelling probe accepts only the opening span. No fabricated Wikipedia edits. Version sensitivity is not truth checking.

## Recount or reproduce

[MS7 models](https://huggingface.co/trashpanda-ata/ms7-wiki-core) · [MS7 dataset](https://huggingface.co/datasets/trashpanda-ata/ms7-wiki-data) · [Pinned downloads and checksums](../../docs/research/reproduce.md#ms7-public-artifacts). The public release supersedes the original local-only storage directions. See [Decision 112](../../docs/research/record/COG-J-112.md).

From the repository root, run `PYTHONPATH=.:src python -m scripts.verify_ms7_eval` with NumPy to recount the [public traces](COG-EXP-021-traces.jsonl) and check their hashes against the [receipt](COG-EXP-021-assessment.json). This does not require model files. Each trace indexes the frozen question and source order, preserving calls, returned references, selected reference, outcomes and offsets without republishing the paragraphs. An absent-case nonquote and a wrong quote are scored differently. The public recount validates ranges against recorded lengths, not the content of a remote page.

To reproduce inference separately, obtain the pinned Parquet file, prepared ranker directory, [reader directories](../../examples/README.md) and matching SDK files from the model repository’s `states/` directory. The study used `python -m scripts.ms7_controls DATA CONTROLS` before assessment. With `PYTHONPATH=.:src`, `HF_HUB_OFFLINE=1`, CPU only, one thread, use `python -m scripts.ms7_eval STAGE SNAPSHOT RANKER CONTROLS STATES MODELS OUT` for `bm25`, `scalar`, `native`, `pre11`, `scratch11`, `scratch23`, then `minilm`, `densephrases` in a fresh output directory. Finally run `python -m scripts.ms7_score reports/cognition/COG-EXP-021-panel.json OUT`. Exact replay requires matching checkpoint digests; new fits are not byte-equivalent by assumption. No assessment subjects should be reused to choose a new policy.

## Training a Wikipedia evidence selector

**The pretrained core made 424 of 512 development decisions correctly.** The two random starts made 397 and 388. Both random starts called search more often when needed, but also called it more often when the local paragraph already sufficed. These are development decisions on constructed inputs, not answers to fresh questions.

[Run receipt and all validation checks](COG-EXP-021-retry.json) · [Protocol](../../docs/experiments/COG-EXP-021-protocol.md#offline-fit-lock--24-december-2026) · [Decision](../../docs/research/record/COG-J-109.md)

## Selected checkpoints

Each of the same 128 reviewed questions supplied four views. Read means accepting useful local evidence, search means rejecting a misleading local paragraph, select means choosing the correct paragraph from five, and decline means refusing all five. Each action column is out of 128. All four is a descriptive count of questions with no errors across views, not a sequential tool run.

| Start | Best / last step | Read | Search | Select | Decline | All four | Best accuracy | Last accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pretrained 11 | 6,250 / 11,250 | 125 | 88 | 113 | 98 | 72 | 82.8% | 80.5% |
| Random 11 | 6,250 / 11,250 | 111 | 94 | 104 | 88 | 67 | 77.5% | 73.4% |
| Random 23 | 5,000 / 10,000 | 105 | 95 | 90 | 98 | 51 | 75.8% | 75.6% |

On the 1,800 other, unreviewed development questions, agreement with weak labels at the selected checkpoints was 79.2%, 71.9% and 74.3% respectively (7,200 decisions per arm). The two scratch runs changed order. Those labels can miss alternate answers; do not combine them with the reviewed set. Selection itself favors high development scores. The pretrained backbone used a different learning rate, and only one pretrained run was tested. This comparison cannot isolate the effect of pretraining or establish general superiority.

The pretrained model missed 40 needed searches and declined incorrectly or picked an unsupported passage on some lists. Its 113/128 selection count assumes a supporting passage is present. Natural lexical search found the annotated support in the first five on just 1,520/2,000 development questions before construction. No end-to-end accuracy follows from multiplying these numbers. Neither a frozen reader, a live request nor the independent assessment was run.

## Costs and verification

After the [first startup failure](#training-stopped-before-input-transfer), the separately authorized replacement connected on its first try after a 12-second startup delay. The cause of the initial failure remains unknown. Code and model unchanged from `63eeb56`, recovery authorization `047f899`. On 24 December 2026 one Tesla T4 ran all three 4,991,873-parameter arms concurrently, 32,500 optimizer updates total (2,080,000 view presentations, including masked losses). Each stopped after four checks without improvement. The two seed-11 arms processed 199,140,714 non-padding pair tokens each, seed 23 processed 176,980,564. The selected checkpoints are not the final weights.

The replacement used 1,378.29 seconds through release out of 7,200 allowed. Colab displayed 774.60 → 774.18 compute units; the difference is not an invoice. Zero active assignments confirmed. Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0. Peak PyTorch allocated/reserved memory was 1.05/3.32 GB across the arms, not whole-device usage. The 48-step timed window after restore took 5.47 seconds for three arms. Validation plus save and restore at step 16 took 3.54 seconds.

The controller saved 1,619,516,681 bytes of SDK checkpoints off the VM (one probe plus 26 validation states). File header to durable acknowledgement totaled 62.30 seconds. The worker reloaded the probe and the controller checked its optimizer state independently. All 26 validation checkpoints passed digest, state and parameter checks. Predictions were recounted and targets checked against the prepared arrays, without rerunning inference. Run `PYTHONPATH=.:src python -m scripts.verify_ms7 OUTPUT` on the original worker receipts to replay selection and check best/latest states. The public receipt omits individual predictions and weights. No guarantee of bitwise CUDA replay.

## How many scratch cores can share one T4?

Owner: [COG-EXP-021](../../docs/research/record/COG-EXP-021.md)

**Use three concurrent runs for the proposed mixed 256-token workload.** They reached 22.04 optimizer updates/s combined, 7.0% above the fastest tested solo configuration. Two reached 21.54 and were within 5% of peak. For consistently long, five-passage batches, one run was fastest. These are short synthetic measurements, not a model quality result.

[Calibration protocol](../../docs/experiments/COG-EXP-021-protocol.md#t4-concurrency-calibration) · [Receipt](COG-EXP-021-t4.json) · [Decision](../../docs/research/record/COG-J-105.md)

## Capacity versus useful work

| Input per view | Solo updates/s | Fastest tested lanes | Combined updates/s | Fewest lanes within 5% | Most tested with microbatch 32 |
|---|---:|---:|---:|---:|---:|
| Mixed, 128 tokens | 32.22 | 6 | 35.23 | 2 | 24 |
| Mixed, 256 tokens | 20.59 | 3 | 22.04 | 2 | 12 |
| Five passages, 256 tokens | 14.73 | 1 | 14.73 | 1 | 12 |

A lane is an independently initialized model, optimizer, gradient scaler, data and CUDA stream in **one process**, not a separate Python job. The host schedules microbatches round-robin and synchronizes each optimizer round. Event intervals overlapped (median 48% common span at three mixed 256 lanes); this is not proof that kernels executed simultaneously. Mixed means half one-passage, half five-passage views. Each lane accumulates 64 views per step; microbatch 32 requires two backward passes.

- **Batching matters most.** At 256 mixed tokens, going from microbatch 4 to 32 on one lane raised throughput from 4.93 to 20.59. At microbatch 4 even **32 lanes** fit (6.35 GiB reserved), but together they delivered only 4.42 updates/s. Just one update per lane fit in each timed window at that width. The 32-lane ceiling was administrative, not a measured memory limit.
- **GPU activity is not throughput.** Twelve mixed 256 lanes at microbatch 32 sampled 100% activity but ran slightly slower in aggregate than one. Three sampled 94% and delivered 7.35 updates/s each. With five long passages a single lane already sampled 99%.
- **Compute-only projection:** three 20,000-update seeds at the three-lane mixed 256 median would take about 45.4 minutes combined (60,000 / 22.04 / 60), versus 48.6 minutes serially. At three lanes on the five-passage stress case the same arithmetic gives 73.4 minutes. No promise that an hour covers real training. Loading, variable lengths, data transfer, retrieval, checkpointing and validation are outside these timings.
- **Scratch is still a candidate.** Every run started from random weights. This tests the proposed parameter shapes, not whether scratch matches pretrained initialization. No real questions, passages or reader outputs were used. Independent variants and seeds consume separate training work even if they fit simultaneously.

## Run and checks

Frozen at `47b0c91`. One Tesla T4, 15,637,086,208 bytes, driver 580.82.07, CUDA 13.0, PyTorch 2.14.1+cu130, Python 3.13.18. Colab request 2026-12-24 15:44:47 UTC, release confirmed 15:58:11 UTC, 804.28 of 3,600 seconds including setup and verification. Zero active assignments after release. Balance readings 774.88 before and 774.71 after are not a billing reconciliation. No interruption, replacement allocation, rerun or recovery.

All 41 configurations completed: 10,396 timed optimizer updates summed over lanes, excluding three warm-up rounds per case. Each lane had 4,991,873 parameters, seeds 7300 + lane and 8300 + lane for input, fused AdamW and FP16 autocast. No failed update checks. The controller verified chunk digests and the receipt before release. A separate reduction checked the preserved output, runner digest, resource envelope, widths, counts and medians. The calibration intentionally retains no disposable model states.

## All configurations

Median aggregate rate in optimizer updates/s across three windows of at least five seconds each; range is min–max, not a confidence interval. Relative to each profile’s best solo median. Reserved is the process peak PyTorch reservation in GiB, including allocator history and persistent workspaces, not incremental per-model storage or whole-device usage. GPU % is the median of three end-window NVIDIA samples, not tensor-core efficiency. Cases ran in the displayed order. No out-of-memory search: larger widths were skipped if projected reserve would fall below 2 GiB. The observed minimum conservative headroom was 3.93 GiB.

| Profile | Micro | Lanes | Total/s | Range | Per lane/s | Relative | Reserved | GPU % |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| mixed128 | 4 | 1 | 5.05 | 4.53–5.24 | 5.05 | 15.7% | 0.14 | 39 |
| mixed128 | 8 | 1 | 9.53 | 8.75–10.09 | 9.53 | 29.6% | 0.21 | 38 |
| mixed128 | 16 | 1 | 18.79 | 17.88–19.46 | 18.79 | 58.3% | 0.31 | 40 |
| mixed128 | 32 | 1 | 32.22 | 27.47–32.43 | 32.22 | 100.0% | 0.45 | 63 |
| mixed128 | 32 | 2 | 33.64 | 32.14–34.17 | 16.82 | 104.4% | 0.87 | 65 |
| mixed128 | 32 | 3 | 32.06 | 31.64–34.75 | 10.69 | 99.5% | 1.32 | 66 |
| mixed128 | 32 | 4 | 34.20 | 33.27–35.29 | 8.55 | 106.1% | 1.81 | 63 |
| mixed128 | 32 | 6 | 35.23 | 31.86–35.38 | 5.87 | 109.3% | 2.71 | 73 |
| mixed128 | 32 | 8 | 33.47 | 31.80–34.28 | 4.18 | 103.9% | 3.69 | 68 |
| mixed128 | 32 | 12 | 32.54 | 31.68–33.71 | 2.71 | 101.0% | 5.26 | 85 |
| mixed128 | 32 | 16 | 31.68 | 31.35–32.57 | 1.98 | 98.3% | 6.56 | 87 |
| mixed128 | 32 | 24 | 32.15 | 31.30–32.24 | 1.34 | 99.8% | 9.27 | 100 |
| mixed256 | 4 | 1 | 4.93 | 4.47–5.02 | 4.93 | 24.0% | 1.37 | 37 |
| mixed256 | 8 | 1 | 9.10 | 8.56–9.79 | 9.10 | 44.2% | 1.44 | 45 |
| mixed256 | 16 | 1 | 16.03 | 15.47–17.24 | 16.03 | 77.9% | 1.55 | 76 |
| mixed256 | 32 | 1 | 20.59 | 20.51–21.02 | 20.59 | 100.0% | 1.82 | 87 |
| mixed256 | 32 | 2 | 21.54 | 21.17–22.22 | 10.77 | 104.6% | 2.43 | 91 |
| mixed256 | 32 | 3 | 22.04 | 21.28–22.10 | 7.35 | 107.0% | 3.04 | 94 |
| mixed256 | 32 | 4 | 21.45 | 20.80–21.77 | 5.36 | 104.2% | 3.65 | 90 |
| mixed256 | 32 | 6 | 20.80 | 19.80–21.11 | 3.47 | 101.0% | 4.89 | 88 |
| mixed256 | 32 | 8 | 20.67 | 19.76–20.78 | 2.58 | 100.4% | 6.09 | 93 |
| mixed256 | 32 | 12 | 20.41 | 20.10–20.66 | 1.70 | 99.1% | 8.53 | 100 |
| mixed256 | 4 | 2 | 4.77 | 4.56–4.97 | 2.39 | 23.2% | 1.53 | 36 |
| mixed256 | 4 | 3 | 4.65 | 4.37–5.03 | 1.55 | 22.6% | 1.69 | 39 |
| mixed256 | 4 | 4 | 4.69 | 4.57–4.88 | 1.17 | 22.8% | 1.85 | 40 |
| mixed256 | 4 | 6 | 4.93 | 4.40–4.93 | 0.82 | 23.9% | 2.18 | 37 |
| mixed256 | 4 | 8 | 4.80 | 4.45–4.91 | 0.60 | 23.3% | 2.49 | 37 |
| mixed256 | 4 | 12 | 4.90 | 4.32–4.91 | 0.41 | 23.8% | 3.13 | 32 |
| mixed256 | 4 | 16 | 4.51 | 4.41–4.87 | 0.28 | 21.9% | 3.78 | 36 |
| mixed256 | 4 | 24 | 4.56 | 4.14–4.72 | 0.19 | 22.1% | 5.06 | 42 |
| mixed256 | 4 | 32 | 4.42 | 4.41–4.77 | 0.14 | 21.5% | 6.35 | 41 |
| five256 | 4 | 1 | 4.72 | 4.59–5.00 | 4.72 | 32.1% | 1.37 | 39 |
| five256 | 8 | 1 | 9.16 | 8.58–9.85 | 9.16 | 62.2% | 1.44 | 67 |
| five256 | 16 | 1 | 13.41 | 13.32–13.64 | 13.41 | 91.1% | 1.54 | 97 |
| five256 | 32 | 1 | 14.73 | 14.46–14.75 | 14.73 | 100.0% | 1.82 | 99 |
| five256 | 32 | 2 | 14.30 | 14.25–14.32 | 7.15 | 97.1% | 2.43 | 99 |
| five256 | 32 | 3 | 13.62 | 13.52–13.70 | 4.54 | 92.5% | 3.04 | 100 |
| five256 | 32 | 4 | 13.50 | 13.47–13.50 | 3.38 | 91.7% | 3.64 | 100 |
| five256 | 32 | 6 | 13.72 | 13.68–13.75 | 2.29 | 93.2% | 4.86 | 100 |
| five256 | 32 | 8 | 13.96 | 13.91–14.00 | 1.74 | 94.8% | 6.07 | 100 |
| five256 | 32 | 12 | 13.93 | 13.90–13.96 | 1.16 | 94.6% | 8.52 | 100 |

## Data pilot

[Protocol](../../docs/experiments/COG-EXP-021-protocol.md#data-pilot) · [Pilot receipt](COG-EXP-021-pilot.json) · [Decision](../../docs/research/record/COG-J-106.md). Freeze f25ab65, runner 5fe86e6. The official GCS URLs checked were unavailable anonymously; used the pinned short-answer rendering. Local CPU, source order, no model or random sampling. Download 260,587,604 bytes; scratch 261,329,272 bytes. 129 seconds from transfer through audit, including schema inspection and implementation. No retries or exclusions after scoring.

100 distinct questions and titles from 172 source rows (36 non-paragraph, 14 multiple, 13 alignment/length, 9 other prose/length exclusions). 2,000 passages. Full question retrieved the annotated paragraph first on 72 questions and within five on 87. The training-only oracle improved 17 ranks (85 first, 91 within five). Rank 21 denotes outside the first 20. These are paragraph ranks, not answer scores. Independent text audit of 50 proposed negatives found 49 unsupported, one ambiguous (#16, a different installment) and no clear positives. Retire the entire pilot. The small index likely understates hard-negative noise. At this initial yield roughly 62k of 107k rows could qualify before split and duplicate losses; actual feasibility must be measured. All nine train shards total 2,358,677,671 bytes.

Fixture tests cover local, empty, transport failure, invalid reference, decline, changed source and restoration. For reproduction place pinned shard zero at `0.parquet` in a fresh directory and run `python scripts/ms7_data.py DIRECTORY` with PyArrow 26.0.1 and SQLite 3.45.1. Audit judgements are separate from the rank computation. Retain attribution and CC BY-SA 3.0 terms for Natural Questions and Wikipedia contributors; the public release includes prepared views rather than the original source dumps or review notes.

## Training stopped before input transfer

[Attempt record](COG-EXP-021-training.json) · 24 December 2026 · freeze `63eeb56`. The Drive probe passed. The controller requested one T4, then rejected the first SSH read because it did not match the worker readiness marker. The first read was not preserved and stderr was empty. EOF and unexpected output cannot be distinguished. The same bootstrap emitted the expected marker locally; this does not establish remote readiness. No input payload was sent.

Release took place 6.93 seconds after the allocation clock started. Colab reported zero assignments and 774.60 compute units before and after at displayed precision. No retry in that window. Pretrained 11, scratch 11 and scratch 23 each ran **zero updates** in the first attempt. The synthetic calibration above is not evidence of fitting performance.

## Offline preparation

[Prepared split counts, development exclusions and hashes](COG-EXP-021-prepare.json) · [Ranker](COG-EXP-021-ranker.json). In 407 seconds locally, including review, we found 53,884 eligible questions among 106,926 short-answer rows. Kept 40,000 train (24,852 normalized subjects; 200,000 passages) and 2,000 development (1,342 subjects; 10,000 passages). Retired pilot matches. Normalize case, punctuation and parenthetical title suffixes, reject repeated questions and check shared 16-word beginning, middle and end anchors across passages. These are entity and near-duplicate proxies, not exhaustive resolution of redirects, aliases or pretraining overlap. Pilot-style alignment and WordPiece limits are mechanical, not guarantees of question quality.

Full-question lexical search found the labelled paragraph in the first five on 23,163/40,000 train and 1,520/2,000 development questions. For supervised selection, insert missing positives and remove ambiguous answer matches, use same-size absent lists and shuffle order. These constructed decisions are **not** a measure of natural search success. Lower-rank filling needed 173 random training and two random development distractors. A title- and body-weighted SQLite FTS5 index with a compiled posting-list scorer was checked against SQLite on fixtures.

Five independent model reviewers checked disjoint groups of 40 questions (first 200 shuffled development items, each with one positive and five negatives). They excluded 72 groups for questionable support, ambiguity or an alternative answer. This is not human adjudication. Use the 128 retained groups, each with all four action conditions, for model selection; no post-score replacements. Another audit of every 800th training question’s first distractor found one clear and four possible alternate answers in 50. Down-weight negative-only supervision; mask flagged non-local-positive views. No inference about cleanliness of the other labels.

Reproduce using the nine training shards in manifest order as `0.parquet` through `8.parquet`, and verified files in `ranker/`. The first shard is reused. A 338-byte HTTP redirect exceeded the initial 132-byte metadata download cap; allow redirect overhead while verifying exact final lengths and pins. No digest failed. Use Python 3.12, pinned library versions from the receipt, SQLite FTS5 and a C++17 compiler. With `PYTHONPATH=.:src`, run `python -m scripts.ms7_prepare DIRECTORY collect --retired PILOT/retired.json`, then `dev`, `train` and `verify --retired PILOT/retired.json` in place of the collect arguments. Reuse recorded review indices only with matching inputs. Modified data remains subject to the source terms.

## Reproduce

Verify without GPU or network, using the checkout containing this runner:

```sh
python scripts/bench_ms7.py --verify reports/cognition/COG-EXP-021-t4.json
```

For a separately authorized reproduction on one T4, use the same software and run `python -u scripts/bench_ms7.py --seconds 3300` with an external allocation deadline and release margin. Capture stdout JSON lines in order as the receipt’s `records` array. The worker time limit excludes provisioning and release; shorten it for setup time. Preserve partial lines on failure. The verifier checks the executable digest, adaptive sweep order, recorded lane checks and rates. It cannot remeasure timing or reconstruct discarded training states.
