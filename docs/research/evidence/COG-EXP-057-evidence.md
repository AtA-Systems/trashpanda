# Three-way coding execution evidence

Owner: [COG-EXP-057](../record/COG-EXP-057.md)

[Protocol](../../experiments/COG-EXP-057-protocol.md) · [Report](../../../reports/cognition/COG-EXP-057-report.md)

## Stock

[Receipt](../../../reports/cognition/COG-EXP-057-stock.json), SHA-256 `b65b3763df4bb516504f26b96bb5bd3c30b84f3a12ea26ff616ee5f4675a26ad`. Source `1394683`, 26 December 2026, 6:29:48–6:31:23 PM CST through grading. One attempt, one Tesla T4, seed 42, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6, bitsandbytes 0.49.2. Controller confirmed termination and zero assignments before grading; independently confirmed no active sessions or assignments.

Stock fingerprint matched, zero changed values across all 66 slices. The 24 ordered single-function answers were graded twice per applicable suite in WASI; a separate controller replay reproduced the receipt byte for byte. The top-level input hash covers these 24 prompts. Header plan hashes and caps refer to the [051 FP32 panels](../../../reports/cognition/COG-EXP-051-fp32.json), reused by pinned receipt rather than regenerated. Single-function cap: 768.

## Untrained scramble

[Receipt](../../../reports/cognition/COG-EXP-057-scramble.json), SHA-256 `5f49e650064eb7c6e293f1a0b3e0434510434419fff20d7d887a6e3ed62bb58c`. Source `323f7ce`, 26 December 2026, 6:38:57–6:46:38 PM CST through grading. One attempt on one Tesla T4 with the same software and generation seed as stock. The controller terminated the runtime before grading. Independent checks found no active sessions and zero assignments.

Permutation seed 5701 preserved all 66 slice multisets. Of 2,903,040 selected values, 2,900,523 differed numerically after permutation; the other 2,517 had equal values. The frozen fingerprint matched stock. The receipt’s outer arm identifies the scramble; the nested FP32 plan describes the common generation settings. Controller replay of all 240 stream records reproduced the sanitized receipt byte for byte. Verified task order, maintenance prompt hashes, repair input digest and task difficulty against stock before counting paired changes.

## Final trained endpoint

[Receipt](../../../reports/cognition/COG-EXP-057-trained.json), SHA-256 `7889377d9bb3fd5adcd8d4dbd6a5b3eee35b42fc9983c48baae87615f35bb139`. Source `87dd006`, 26 December 2026, 6:49:02–6:55:01 PM CST through grading. One attempt, one Tesla T4, same seed and software as stock. The controller terminated the runtime before grading; independent checks confirmed no sessions and zero assignments.

Verified all four step-26,614 shards against [056](COG-EXP-056-evidence.md), matching the final state digest and history. All 2,903,040 selected values differed from stock; the frozen fingerprint matched. The selected FP32 values hashed to `92a4e7dd6fcd9ec80f5372fb44453308139ca87e8c26fdc72a1603591690cc59`. A separate WASI replay of the complete 240-record stream matched the published receipt byte for byte. Compared HumanEval IDs, two-file keys, leads and prompt hashes, and single-function input hash, keys and difficulties with both controls. No retries, extra generation or changes to verdicts.
