# MS5E.1 · CPU conformance lock

**22 December 2026 · COG-RQ-019 · One authorized CPU check, not tool training.** [Design](cognition-ms5e1.md) · [Inventory](../../reports/cognition/ms5e1-inventory.md). Baseline `317b0ce` plus separately frozen sources. No existing trained module, checkpoint, tokenizer or public `System.read` path is changed. No D comparison data, training, new allocations, split reservations or learned tool policy.

## Scope after inventory

Strict historical evaluation-key novelty has zero capacity. **Stop E.2 under that requirement.** The constructive inventory supports the contrasts with historically familiar keys, novel complete worlds and disjoint tool splits only. That alternative needs an explicit decision. The already authorized engineering check below consumes zero new keys and makes no novelty claim. E.0b's retired keys are used as integration fixtures, not as evidence of unseen-task generalization. The scripted specialist uses the direct oracle on predicted fields as an explicit test double; no oracle lives in the endpoint or transport.

## Frozen order and budget

One scalar request at a time, CPU, two Torch threads, deterministic inference, attention fast path off, 600 s readout cap after load and pin checks, no resubmission. Include per-installation log writes in that cap. Hash code, tests, inputs, inventory, 18B manifest, tokenizer, installed weights and fixture schedule before the first forward. Strictly check all D snapshots and selected states. Keep failed attempts and stop on integrity errors. Run synthetic transport tests before learned-language integration: malformed/unknown actions, malformed keys, sources, invalid, blank or nonfinite predictions, repeated lookup, faults, mutated events, alternating requests, seven facts and per-transition costs. Test invalid legacy answer parity with synthetic weights. These tests are not part of the learned-language request counts.

Use [fixtures](../../scripts/ms5e1_fixtures.py) in frame room order. Eight six-record pairs use P at index i and N at (i+3) mod 8, not the adjacent E.0b cycle. X uses object i mod 4 and color floor(i/2) mod 4 in the E.0b lists; Y changes only color, Z only object. Swap which of X and Y has +P versus −P, retain −N on both and an unrelated Z contradiction. Share one six-position permutation within each pair drawn by sequential `Random(19024)`. Check X, Y and Z. Require exact grids on both members and exact decisions even for local conflict. This is a small nonadjacent integration check, not a full room-pair audit. Both sign orders of genuine paired local evidence are tested separately. No singletons.

Per start (18001, 18002, 18003), alternate EN and ES per fixture within each block. Run each original reader and reasoner endpoint on 80 distinct nonempty inputs per language, then reader and reasoner in the amended endpoint. Install the script for 106 requests per language: 56 lookups and 50 immediate finishes. Include None, wrong object or color, local sufficiency, an excluded hit, two permissible rooms, a miss, and changed-but-unread stores. Run nine fixed failure challenges per language, then reinstall the reader on the original 80. Total 515 requests per start/language including references and controls. No simultaneous execution. The complete manifest, including source versions, is determined by the code, not selected after readout.

## Acceptance and replay

All [design checks](cognition-ms5e1.md#e1-acceptance-plan--proposed-not-executed) must pass per start and language. Exact legacy parity is relative to each reference, **not** a correctness gate on off-task specialist answers. Nonempty legacy controls require one module invocation and no external access. Require exact agreement through restored tokens including rejection behavior. For each positive scripted case require full predicted query and fact multiset; exact ordered request or no dispatch; correct response transport and unmodified step-two input; exact terminal code and both generated strings. Count any language miss as a failure, not an excuse for replacing the fixture. Each shortcut must fail its intended rule. Fail wrong arguments even if the room is correct, and check the wrong/blank terminal actions are not rescued. No pooled pass.

Preserve complete ordered traces for the integration blocks including rejected attempts. `Initial` is explicit; step inputs have raw byte hashes, with event and answer values and masks losslessly reconstructible from saved categorical grids, predicted IDs and the frozen one-hot codec. Archive original and restored traces separately within the same bundle. Offline verification reconstitutes wires and checks hashes, dispatches, state transitions, terminal codes, tokens and snapshot fingerprints against independent pins. It never invokes a trained module or rereads the external source. Source maps are disposable fixtures; traces include returned payloads. No acceptance of a live restoration flag alone.

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -B -m pytest -q tests/test_ms5e1*.py
# Only for a separately approved replication, with a fresh destination:
python -B -m scripts.ms5e1 freeze "$MS5A" "$B2B" "$C3" "$D_RESTORED" "$DEST"
python -B -m scripts.ms5e1 run "$MS5A" "$B2B" "$C3" "$D_RESTORED" "$DEST"
python -B -m scripts.ms5e1_report "$DEST/traces.json.gz" "$DEST/report.json"
```
