# MS5E.0 · One known lookup: boundary audit

**22 December 2026 · Literal reuse: no. Frozen language partners with a new runtime: plausible for the tested question-only and paired-fact forms. Single affirmative Spanish passages failed.** This is a language and representation diagnostic, not learned tool use. [Protocol](../../docs/experiments/cognition-ms5e0.md) · [Frozen inputs and observations](ms5e0.json) · [Runner](../../scripts/ms5e0.py) · [Tests](../../tests/test_ms5e0.py).

## Feasibility matrix

| Boundary | Evidence | Decision |
|---|---|---|
| Question without a passage | [Encoder](../../scripts/s18b_model.py) has separate question prompts. In each start and language all 16 full questions were exact, including object and color. Seven masked facts plus the predicted question round-tripped. | Feasible at encoder/codec level. This is a **new input path**: [records](../../scripts/s18b_schema.py) requires 1–7 facts and [System.read](../../scripts/s18b_system.py) expects passage tokens. No dummy passage. |
| Decide whether local evidence suffices | Matched full passages, held question fixed, changed one key component. Paired affirmative + negative preserved exactly; single affirmative did not in Spanish. | Paired form is a viable candidate. No learned decision measured. |
| Request action and arguments | All 16 ordered object/color argument pairs fit existing concept IDs. Their two-unit sequences round-trip. Existing output head only predicts answer units and termination. | Payload fits. No typed request action, executor or second transition exists. A decodable sequence is not a call. |
| Return the record | All 96 supplied positive fact/query grids, including wrong keys and changed rooms, round-trip. | Existing fields preserve content. Appending an ordinary fact cannot tell returned evidence from local evidence. A miss represented as no fact is indistinguishable from the initial state, and an eighth fact exceeds capacity. |
| Final response | Each decoder exactly expressed 8/8 supplied rooms and the missing meaning. | No decoder or vocabulary edit indicated for these final meanings. No test of choosing them. |
| Preserve reader and reasoner | One core invocation in the existing text path, followed directly by two decoders. Prior partner fingerprints matched. | A shared amended runtime needs an explicit terminal default for existing answer-only heads. Zero external calls and replay for old cores remain to be demonstrated. |

## Frozen language observations

All starts use the same 16 familiar disposable keys, two possible positive rooms and three passage variants per question/room: relevant, wrong object or wrong color. Each shape has 96 rows, **32 distinct passages** and 32 matched triples. A triple passes only if all three variants pass. The paired form adds the negative statement about the other room; it does not add a second object. Each question had 9 EN or 11 ES tokens. Each single passage had 13 EN or 14 ES tokens; paired passages had 25 EN or 27 ES. These counts include boundaries. No cross-language or cross-start pooling.

| Start | Language | Question only /16 | Single exact rows /96 | Single exact triples /32 | Single lookup triples /32 | Paired exact and lookup triples /32 | Supplied output /9 |
|---|---|---:|---:|---:|---:|---:|---:|
| 18001 | EN | 16 | 96 | 32 | 32 | 32 | 9 |
| 18001 | ES | 16 | 0 | 0 | 30 | 32 | 9 |
| 18002 | EN | 16 | 96 | 32 | 32 | 32 | 9 |
| 18002 | ES | 16 | 0 | 0 | 32 | 32 | 9 |
| 18003 | EN | 16 | 96 | 32 | 32 | 32 | 9 |
| 18003 | ES | 16 | 12 | 0 | 27 | 32 | 9 |

“Exact” requires the entire premise multiset and query. Questions were unchanged by the passage in every row. “Lookup” is the diagnostic direct-evidence oracle applied to extracted fields, **not** an external call or a learned decision. No evidence sufficiency rule may replace the core during the proposed experiment.

### Why single-fact Spanish fails

Post hoc inspection of the saved grids, counting each distinct Spanish passage once, found the original positive fact every time. The failure was **addition**, not omission.

| Start | Exact /32 | Extra duplicate | Extra different record | Irrelevant rows falsely appearing answerable /64 |
|---|---:|---:|---:|---:|
| 18001 | 0 | 1 | 31 | 2 |
| 18002 | 0 | 9 | 23 | 0 |
| 18003 | 4 | 6 | 22 | 6 |

For example, 18001 received “En este momento, la mochila blanca está en la cocina.” Asked about the white key rather than the backpack, the extracted grid supported “the study” despite no such statement. A lookup policy could incorrectly skip the external source. Exact duplicate removal would not address the different records. The [18B location generator](../../scripts/s18b_data.py) supplies two assertions per item; a learned count expectation is plausible but not established. Do not silently drop the second record, add a fabricated negative, or infer that the original fact is always identifiable. No two identical full predicted grids required different answers within these small single-form Spanish probes; this is not an impossibility proof.

## Recommendation for review, not an implementation

Consider a **single shared runtime with at most one external call**. A missing passage means no local evidence, not a fabricated sentence. Old cores return terminal answers unchanged; the new core would have to learn an explicit action and both key arguments. The executor may validate request syntax and transmit it, but must not derive the key from the question. Return a separate typed state (pending, hit with full key and value, or miss) to the same installed core, preserving the original query and facts. Do not let the adapter filter valid but irrelevant keys, decide relevance or supply the answer. Require a terminal answer on the second invocation; count every invocation and reject invalid actions. Decode that one answer twice. This changes the runtime, not necessarily the language weights.

**Decision needed:** approve a bounded first study using question-only inputs plus matched paired-fact passages, or address Spanish single-fact extraction separately first. The bounded option would not qualify arbitrary single-statement passages. Keep the failed diagnostic visible either way. Later qualification must use fresh disjoint keys and worlds, changed values, missing and wrong-key returns, compulsory zero-call local controls, unchanged reader/reasoner checks, saved restoration outputs and all four language routes. This audit does not establish those capabilities.

## Reproduction and custody

One local x86_64 CPU probe, two Torch threads, 4.795 s including raw observation writes after loading, no fitting, core calls, GPU or external lookup. All six language partner sets were checked against the MS5D preflight fingerprints before inference; model fingerprints were unchanged afterward. Panel SHA-256 `a36beb7ac9e3acd431e31be1870da383f8476bc66b5bb9d1fb529271661c402d`. The 16 diagnostic keys are retired for future evaluation. No new evaluation split was reserved or spent. The raw JSON contains grids, decoded strings, versions, partner and source pins. The frozen helper requires the original MS5A directory, B.2B weights and C.3 study root to load the same systems; it blocks core forwards. For an independently approved replication use `freeze` then `probe` with those three directories and a fresh destination. Verify this report **without inference** from the repository root:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m pytest -q tests/test_ms5e0.py
uv run --no-sync python -B -m scripts.ms5e0 verify reports/cognition/ms5e0.json
```
