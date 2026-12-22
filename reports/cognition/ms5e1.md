# MS5E.1 · A bounded lookup and an exact return to the reader

**Runtime conformance passed. Historical key novelty failed.** The new [transport](../../src/trashpanda/cognition/lookup.py) permits a single read-only request and at most two cognitive calls. The frozen language components worked with a scripted specialist, and switching back reproduced the original reader. The script, not a trained model, decided when and what to request. This is not tool qualification or evidence that an unchanged one-pass system can use a tool.

[Design](../../docs/experiments/cognition-ms5e1.md) · [Execution lock](../../docs/experiments/cognition-ms5e1-run.md) · [Inventory](ms5e1-inventory.md) · [Counts](ms5e1.json) · [Complete traces](ms5e1-traces.json.gz)

## What passed

Each entry below applies **separately to English and Spanish input**. A scripted success requires exact question and premise multiset, correct dispatch or no call, correct state and answer code, and both output languages. Legacy columns measure equality to the original endpoint, including rejection, not location accuracy.

| Start | Reader parity | Reasoner parity | Script | Challenges caught | Restored reader parity |
|---|---:|---:|---:|---:|---:|
| 18001 | 80/80 | 80/80 | 106/106 | 9/9 | 80/80 |
| 18002 | 80/80 | 80/80 | 106/106 | 9/9 | 80/80 |
| 18003 | 80/80 | 80/80 | 106/106 | 9/9 | 80/80 |

The 18001 reasoner rejected **47/80 per language** with invalid answer codes, exactly as in the original endpoint. There were no other legacy rejections. A valid code need not be correct. The off-task reasoner was neither repaired nor required to solve location queries. Every legacy request made one core call and zero lookups. The restored reader block matches the first reader block in full, not just in accuracy. Partner and core fingerprints matched before and after every installation.

Of 106 scripted requests per cell, 50 finished locally and 56 made one exact lookup. A bare question, an absent item and negative-only mentions needed external evidence. Local support or contradiction did not. The six-fact cases changed which item had support while preserving mentions and an unrelated contradiction. Eight nonadjacent room pairs are a limited check, not exhaustive coverage. All inputs used retired E.0b keys. Store edits, translations and starts repeat fixtures and do not supply independent evidence of generalization.

The [nine controls](../../scripts/ms5e1_fixtures.py) exposed unconditional calling on paired support, never calling on a bare question, and skipping retrieval on a negative mention. Checking only object or color accepted the wrong hit; blind copying ignored an exclusion. A wrong argument failed even with the correct final room. On a valid hit the decoders rendered a deliberately wrong finish and rejected a blank finish instead of copying the room. The runtime conveys the returned key unchanged; relevance is a policy decision.

## Custody and cost

22 December 2026, one local x86_64 CPU pass, two threads, Python 3.12.3, Torch 2.15.0+cpu, tokenizers 0.23.3. Fixture seed 19024. Per start: 1,030 requests, 1,156 cognitive calls, 126 lookups including challenges. Total 3,090 requests in **562.927 s** of 600 s after loading. No retry, recovery, training, GPU or new split. See the [runner](../../scripts/ms5e1.py) and [endpoint](../../scripts/ms5e1_endpoint.py). The plan contains tokenizer, manifest, source hashes, selections and input tokens. Every archived block matched its separately written log. The [offline verifier](../../scripts/ms5e1_report.py) reconstructs categorical wires and checks transitions from observations, not by rerunning inference.

- Plan: `3f05c6862f5de2b515d92f2e86881c65ddb83ea9469cb7cb10709e2213ae134f`
- Gzip SHA-256: `7f7274848c1faa4226ba2ec500602f8d18c14df518eab69caf556c7813fa561f`

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m scripts.ms5e1_report reports/cognition/ms5e1-traces.json.gz reports/cognition/ms5e1.json
uv run --no-sync python -B -m pytest -q tests/test_ms5e1*.py tests/test_replay_ms5e1.py
```

## Why E.2 is blocked

All 176 unretired keys were queried in both historical training and retention. No unseen singleton item groups remain. Only two of 4,760 legal item/room pairs are unseen. The inventory found 886,767 unused three-item groups, enough for disjoint tool splits with familiar keys and separate distractors and faults. That would test new assignments and changing external facts, **not** unseen keys. Decide whether that weaker novelty criterion answers the research question before designing E.2. No broader coverage, singleton repair or learned tool capability follows from this pass.
