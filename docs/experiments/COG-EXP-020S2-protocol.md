# MS6 · Corpus learning before interface alignment

Owner: [COG-EXP-020S2](../research/record/COG-EXP-020S2.md)

**Proposed · [experiment sequence](../research/record/COG-EXP-020S2.md#experiment-sequence).** Does exposure to more distinct prose improve recovery of meaning beyond the effect of more optimization steps? Train independent English and Spanish readers and writers before choosing the message format. The primary comparison is **fresh versus repeated text at the same work**, not a comparison of English and Spanish loss.

The only approved activity is one synthetic T4 calibration, **not** HPLT preparation or acquisition training. The first proposed training authorization covers preparation and the 10M checkpoint only. The 100M comparison and 1B extension each require a separate decision. No custom corpus blend, core, search or bilingual alignment in S2.

## Corpus and sampling

Use the monolingual [HPLT 3.0 release](https://huggingface.co/datasets/HPLT/HPLT3.0/blob/3394d6ba8dae4da834e3b11771daf95028a960b1/README.md) alone. The Hugging Face revision pins documentation, **not** the externally hosted data. These SHA-256 values identify the raw map bytes observed during design:

| Language | HPLT map | SHA-256 |
| --- | --- | --- |
| English | [eng_Latn](https://data.hplt-project.org/three/sorted/eng_Latn.map) | `0cc93612a76051e43a904349442e8c0820f47bc4671dc34f5cd638a9ee1cef24` |
| Spanish | [spa_Latn](https://data.hplt-project.org/three/sorted/spa_Latn.map) | `71f5712b88233d940ba25df782073a2b6dca2705964cdd44fdfe8392e779d59a` |

1. **Reserve first.** Before selection, review provenance, permitted uses and publication scope. Lock disjoint groups for acquisition, language-model validation, probe fitting and assessment, alignment including anchors, core training, each later development panel and sealed [S5](COG-EXP-020S5-protocol.md). Hold out publishers and long-form fictional narrative as a transfer genre. Exclude Wikipedia, detected mirrors, translated releases, benchmark copies and parallel text. Group related stories, versions, translations and focal entity aliases across languages. Reserve groups before sampling; quarantine uncertain matches. Never expose sealed answers to training or selection.
2. **Sample across the map.** Shards are quality-sorted; do not take the first N rows. Use Web Docs Scorer bands 5–6, 7–8 and 9–10 in a 20:50:30 ratio by training bytes for both languages. These are design weights, not estimates of population frequency. Within each band interleave the two available score bins, ordering shards by SHA-256 of `S2-v1|language|shard-URL` (UTF-8, lowercase hex, ascending). Stream in round-robin chunks of 1,024 records per active bin, advancing to its next shard at EOF. Process in logical order regardless of worker completion. Record shard, ordinal, document ID, source domain, crawl date, quality, language confidence and content hash. Verify map hashes before streaming and hash each consumed source prefix for replay.
3. **Filter identically.** Require the target language as top prediction with probability at least 0.90. Exclude missing provenance, flagged personal data, boilerplate, markup-heavy or corrupt rows. Normalize line endings and Unicode NFC; keep accents, case and punctuation. Across both languages remove exact duplicates and cluster near duplicates at word five-gram Jaccard ≥0.8 using deterministic candidate generation. Apply independent checks to English too: HPLT does not claim global English deduplication. Record missed-match audits, exclusions, and a versioned rule set for language, genre, privacy, aliases and cross-language overlap before freezing the manifest.
4. **Build nested streams.** Pack accepted documents in deterministic order within each band. In each ten updates allocate two to 5–6, five to 7–8 and three to 9–10, in that order. Carry unfinished documents forward in their own band. Cap each registrable domain at 1% of bytes per language at every checkpoint. Keep earlier prefixes immutable; reject later collisions rather than reshuffling. Record byte offsets, boundaries and final stream hashes. All starts and both components use the same stream per language. Do not cycle documents in the fresh arm. Reject excess rows rather than carrying a backlog into later tiers. Report actual domain shares per tier. Use a disk-backed index of document hashes, candidate signatures and reserved entities, capped at 32 GiB within scratch. Stop rather than evicting earlier groups or weakening overlap checks.
5. **Check coverage before training.** On a separate preparation sample, review 200 documents per language stratified by band for language, translation, domain, native prose and document quality. Require ≥95% usable native prose and ≥10% each news, explanation and public information by reviewed document count. Report Spanish regional evidence including Spain, Latin America and unknown; a web domain alone does not establish origin. Stop on insufficient coverage, unresolved leakage or a changed source rather than silently changing weights or substituting datasets.

## Independent model specification

Each language gets one bidirectional reader and one causal writer, trained separately from scratch. No shared parameters, partner feedback, answer labels, anchors or translation pairs. Same architecture for all four; no model-size sweep.

| Item | Proposed setting |
| --- | --- |
| Input | UTF-8 bytes 0–255 plus BOS and MASK; one processed token is one source byte, not a word or HPLT tokenizer token |
| Backbone | 6 pre-norm Transformer blocks, width 384, 6 heads × 64, rotary positions, 512 positions, dense 1,536-wide GELU MLP |
| Parameters | Bias-free projections, two RMSNorm scales per block and one final scale, tied input/output embeddings, no learned positions or extra heads: **10,720,896** per backbone |
| Reader | Replace exactly 77 of 512 bytes with MASK in seven non-overlapping 11-byte spans within documents. Report loss separately on complete versus partial words and test whole-word masking on validation only. Byte recovery is not a semantic score. Predict only masked bytes with bidirectional context. |
| Writer | Shift the source right one byte within each document/window, beginning with BOS. Causal next-byte loss on all 512 target bytes. |
| Packing | Block attention across documents. Reset positions at boundaries and new windows. No source byte lost to specials or padding. |
| Optimization | AdamW, β = (0.9, 0.95), ε = 1e−8, weight decay 0.1 on matrices only, global gradient norm clip 1.0, no dropout. Warm up linearly over 100 updates to 0.0003 then hold constant across tiers. |
| Numerics | T4 FP16 autocast with dynamic loss scaling (initial scale 1,024); FP32 master weights, reduction and AdamW state. Effective batch 32 × 512 = 16,384 source bytes per update; accumulate four microbatches of eight, unscale before clipping. Stop on any skipped or nonfinite update without advancing the committed cursor. |

Derive independent initialization and masking streams by language, component and start (11, 23, 47). Pair the arms within each start. Index corruption randomness by update and row, not document ID, so repeated text receives new masks. Save model, optimizer, scheduler, scaler, RNG, data cursor and manifest hash at tier boundaries and at most 250 updates apart. Use fixed step checkpoints, never best-of-run selection.

## Acquisition curve and compute ceiling

| Tier | Updates per trajectory | Source bytes per trajectory | Decision |
| --- | ---: | ---: | --- |
| Zero | 0 | 0 | Untrained backbone, same probe supervision |
| 10M | 610 | 9,994,240 | Check learning, stability, language balance and measured cost |
| 100M fresh | 6,100 | 99,942,400 | Continue on new documents |
| 100M repeat | 6,100 | 99,942,400 | Fork the exact 610-step state and cycle the first stream nine more times |
| 1B fresh | 61,000 | 999,424,000 | Conditional extension of fresh only, never a default run |

There are 12 trajectories per arm (two languages × two components × three starts). The first 610 steps are shared, not billed twice. Through both 100M arms this is 12 × (6,100 + 5,490) = **139,080 updates, 2,278,686,720 processed bytes** across models. Distinct corpus bytes are far fewer. Log actual words, characters and unique bytes per language. Equal bytes do not imply equal linguistic exposure; report this limitation for Spanish accents and morphology.

Use one T4 at a time with resumable trajectories. Cumulative accounting limits remain 1.5 × 10¹⁶, 2.3 × 10¹⁷ and 1.3 × 10¹⁸ FLOPs respectively for the three training tiers. Keep synthetic calibration separate. For each tier propose a cumulative GPU-hour ceiling of **twice** projected training time rounded up to the next half hour, using separate reader and writer rates and equal processed bytes, not the arithmetic mean of rates. Require review of I/O, validation, probes, interruptions and measured overhead before authorizing each cap. Charge failed attempts and recovery against it. Never assume one uninterrupted session.

## Reusable T4 calibration · synthetic only

One allocation, 15 minutes from request through teardown. No corpus, labels, downloads of model weights or persistent model output. The standalone `scripts/bench_ms6_s2.py --run` is the workload definition. Run sequential reader and writer, seed 11, dense math attention, two artificial 256-byte documents per window, no cross-document attention. Five warm-up updates then five synchronized 25-update windows per role. Include synthetic generation, transfer, masks, accumulation, gradient clipping and optimizer. Report peak allocated and reserved memory. Time serialization and fresh-process replay separately, never as persistent-storage throughput.

Require initial FP16 versus FP32 loss difference ≤0.5% on the same microbatch, zero skips, peak reserved below 90% of device memory, positive rates, and exact next loss and state digest after reconstructing the model, optimizer, scaler, RNG and step-derived cursor in another process. Pass the serialized state through a volatile pipe only. This tests process restart, **not** durable recovery. Before corpus training, independently verify off-instance storage capacity and a read-back with deletion of the VM copy; the small-checkpoint store cannot be assumed to fit. No retry on failed calibration without review.

Reuse this measurement for scheduling when hardware, runtime family, model, precision, masks, attention backend, optimizer and effective/microbatch shapes match. Seeds, corpus changes and longer durations alone do not warrant a separate GPU benchmark. Check live throughput during the first 100 already-budgeted updates. If it differs by more than 25%, revisit the projection, not the scientific outcomes. For a changed workload profile the affected part only, with approval. Do not transfer this estimate to smaller historical FP32 models or new core architectures.

For planning, charge dense training at `6P + 12 × layers × context × width` = 78,481,152 FLOPs per byte, including a full-attention allowance for both models. This estimates 1.79 × 10¹⁷ training FLOPs through 100M, not measured throughput. Add profiled auxiliary work separately. Limit preparation through 100M to 128 CPU-hours, 64 GiB host RAM, 128 GiB scratch and 256 GiB network input; review new preparation limits before 1B. Use a streaming reader, not full downloads. Stop at the first cap. Record throughput and peak memory after the first 100 updates; if projected work exceeds budget, stop for review. Resume only from a verified matching checkpoint within the original remaining allowance.

## Measurement and decisions

- **Acquisition:** score 1,024 held-out 512-byte windows per language at each checkpoint. Report reader bits per masked byte on fixed masks and writer bits per predicted byte. Never compare the two losses as the same task. Stop on nonfinite loss, corrupted replay or lack of improvement over zero in either component’s mean validation loss in either language at 10M. This is a feasibility gate, not semantic qualification.
- **Meaning:** for each language and phenomenon (role binding, negation, cross-sentence reference), propose 1,000 training and 500 disjoint assessment families. Each contains an original, a meaning-changing minimal edit and a stable paraphrase. Use balanced binary decisions: which of two mentions fills a role, whether a proposition is affirmed, or which antecedent is referenced. Counterbalance order and surface cues. Require two independent native speakers per language and third-party adjudication before scoring. This is 9,000 families across both languages, separate from the acquisition corpus. Reserve the assessment sources and groups before sampling, but defer the full annotation budget and labels until the 100M comparison. The 10M feasibility check needs only acquisition validation. Score saved zero and 10M checkpoints retrospectively on the same locked probes before comparing semantics. Include unseen constructions and focal entities.
- **Probe:** freeze the reader. Concatenate mean final-layer states at annotated predicate and two candidate spans, using fixed empty vectors for unused positions. Fit a separate L2-regularized logistic regression per phenomenon and language on standardized features (training statistics, C = 1, intercept, maximum 1,000 iterations). Compare identical labels and a fixed shuffled-label control at every checkpoint. Compare a span-position-only probe and a local spelling-only probe under the same splits; withhold a semantic interpretation if these match the contextual score. Gold spans test decodability, not autonomous extraction. Writer qualification remains in [S3](COG-EXP-020S3-protocol.md).
- **Primary outcome:** all three decisions right per family, macro-average the three phenomena within each language. Compare fresh minus repeat at 100M per language and start. Resample document/entity groups jointly across arms and starts 10,000 times with seed 47. Report paired 95% intervals and individual starts. Require positive lower bounds in both languages for a diversity benefit; otherwise report mixed or inconclusive evidence. Keep regularization identical and report training versus validation gaps by arm. Repetition can overfit at constant learning rate; this contrasts new text with repetition under one optimizer, not genre diversity in isolation.
- **Advance:** a fresh checkpoint qualifies for [S2A](COG-EXP-020S2A-protocol.md) only if its mean across starts beats zero and shuffled-label performance in both languages with positive paired lower bounds. Retain zero and the cheapest and largest distinct qualifying checkpoints. If none qualifies, diagnose before scaling. Consider 1B only if 100M fresh qualifies and improves over 10M in both languages, with review of measured costs. No automatic escalation.

## Hugging Face publication contract

Use the [trashpanda-ata organization](https://huggingface.co/trashpanda-ata). These are reserved names in the design, not claims that repositories or checkpoints exist.

| Repository under `trashpanda-ata` | Contents after review |
| --- | --- |
| `ms6-s2-corpus` (dataset) | Versioned selection manifest, source revisions and hashes, preprocessing recipe, deterministic replay command, exclusions and aggregate language/genre counts |
| `ms6-s2-reader-en`, `ms6-s2-reader-es` | Reader configurations, byte vocabulary, weights and evaluation cards by arm, step and start |
| `ms6-s2-writer-en`, `ms6-s2-writer-es` | Corresponding writer artifacts, with causal objective and limits clearly identified |

Use paths `arm/step/start/` within each model repository. Publish the selection recipe for off-the-shelf HPLT, not a mirror of web text. A future custom blend requires its own publishable dataset plan. Review source permissions, metadata privacy and model-release terms separately. Exclude raw URLs containing personal data, credentials, optimizer state and sealed panel identifiers or labels. No upload before release approval.

Use immutable Hub commit IDs and SHA-256 checksums for each released artifact. Include portable loading code, safetensors weights, source commit, seeds, byte budgets, hardware, cost, recovery decisions and limitations. From a clean checkout reproduce the selected stream hash, load every released variant and match fixed public fixture outputs within a preregistered numerical tolerance. Link the GitHub study, report and Hub revisions both ways. If publication or replay is blocked, record the blocker rather than claiming release or discarding a negative result.

## Shared execution and scoring rules

Before training, freeze reviewed source permissions, implementation commit, split inventories, manifest and durable replay tests, operator and approved budget. Lock labels before semantic comparisons. No corpus acquisition, additional allocation or release is authorized here. Verify and commit each study separately before starting the next. Never promote a development panel to confirmation.

For later QA studies, EN→ES means English question and supplied English passages, Spanish answer. Score EN→EN, EN→ES, ES→EN and ES→ES separately. Count invalid and missing responses as errors. Report counts per start, paired group intervals and worst-route results. Neither edits, routes nor starts are independent documents. No sealed scores before S5 or requalification of MS5 checkpoints.
