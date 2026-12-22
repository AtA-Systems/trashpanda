# MS5E.1 review · Reject malformed finishes and test role shortcuts

**Post-run engineering audit, not a second conformance run.** [Original report](ms5e1.md) · [Execution lock](../../docs/experiments/cognition-ms5e1-run.md). Antigravity reviewed supplied source and reports, not the actual execution. We checked its objections locally without calling trained models. The original result stands **only for the recorded fixtures**. The original transport did not reject every malformed answer.

## An error after END was silently accepted

An action `(room, END, −1, 0, 0)` or `(room, END, 118, 0, 0)` passed prefix validation in a 118-concept domain. The endpoint then declined to decode the malformed payload without recording an error. A pre-run transport test even allowed arbitrary integer suffixes. The distinction is between **wire validity** (all five IDs must be in range) and **meaning** (only the prefix through the first END counts). The [runtime](../../src/trashpanda/cognition/lookup.py) and [endpoint](../../scripts/ms5e1_endpoint.py) now share that payload check. In-range suffixes remain uninterpreted. A malformed finish before or after a lookup records `invalid_answer`, without a substitute answer or extra access. Legacy, in-range blank predictions retain their existing masked output.

All 3,090 original terminal predictions had five in-range IDs. The archive SHA-256 remains `7f7274848c1faa4226ba2ec500602f8d18c14df518eab69caf556c7813fa561f`. No rescore with models, threshold change, rewritten plan or replacement observation. The [five superseded files](ms5e1-sources.zip) are source evidence, not runtime imports. For **only** the original plan `3f05c6862f5de2b515d92f2e86881c65ddb83ea9469cb7cb10709e2213ae134f`, the verifier compares the archived files to their original source hashes and unchanged files to the checkout. New plans use current sources. The new verifier is a retrospective check, not the one frozen before collection.

## Replay and controls

The original reduction assumed that every trace reached a terminal code. The [transport audit](../../scripts/lookup_audit.py) checks costs, allowed action sequences, recorded payloads and failure stages. The [reducer](../../scripts/ms5e1_report.py) retains nonterminal failures as failures, checks no rescue and distinguishes skipping a lookup from requesting the wrong key. An exception or malformed object not serialized by the transport cannot be reconstructed from its error code. The earlier suspected empty-string discrepancy was not observed: `decode_text` already returns `None` for empty text.

The report reproduced byte-for-byte. All 45 installation blocks also matched the separate local logs by JSON content. The public archive alone cannot establish this latter comparison. An optional third CLI argument points to the original log directory when available. [Tamper tests](../../tests/test_replay_ms5e1.py) cover log mismatch, altered restoration and repeated lookup. [Rejection tests](../../tests/test_lookup_audit.py) use supplied wires only.

The [expanded synthetic controls](../../scripts/ms5_lookup_controls.py) cross eight nonadjacent room anchors on the 16 retired E.0b keys, including both exclusions, both wrong fields, misses, changed rooms and unread stores. Exact transport on 488 reference cases (96 immediate, 392 lookup); 88 deliberately bad policies caught. These are **not** new frozen-language observations. The original bilingual integration exercised the full fault battery only at anchor zero.

## What the inventory can establish

The [historical verifier](../../scripts/ms5_history_check.py) reproduced the 18B training manifest (including tensor hashes) and all 11 B.1–C.4 panel hashes. [Receipt](ms5e1-history.json): the ordered 20,000 training and 1,408 retention location rows matched, including 476 shared prompts. All 176 remaining keys were queried in both. The five unseen legal key/room pairs after training fall to two after retention **under conservative passage exposure**: every mentioned item consumes the passage's pair even if it only appears with one of those rooms. This is not a count of explicit item-to-room assertions.

The completed deterministic replay took 341.992 s wall time on the local x86_64 CPU, one Torch thread, using the original generators and seeds. Two partial development replays stopped for code revisions, not failed model starts. The 18A bank pin and counts (7,840 inputs, 1,000 bag pairs) were restored from public metadata; no independent re-audit of bank examples. Prior retirements and reservations were inputs, not drawn anew.

The [role bound](ms5e1-roles.json) replaces fixed-role blocks as evidence of feasibility: four object-disjoint quartets, 32 keys per quartet, 32 fresh same-object support-switch triples, 32 same-color switches and 32 absent-query triples per quartet. All 128 keys occur in query, distractor and both fault roles. At least six adjacent and seven step-three choices of local pair plus disjoint changed-hit pair survive per triple, respecting 18A exclusions even on fault keys. These are alternatives, not independent trials. No quartet assigned to a split. This count does not certify a final balanced panel, reserve future swap capacity or eliminate all shortcuts.

## Reproduction

From a clean checkout with project dependencies, CPU only:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m scripts.ms5e1_report reports/cognition/ms5e1-traces.json.gz reports/cognition/ms5e1.json
uv run --no-sync python -B -m scripts.ms5_lookup_controls
uv run --no-sync python -B -m scripts.ms5_history_check
uv run --no-sync python -B -m pytest -q tests/test_ms5e1*.py tests/test_replay_ms5e1.py tests/test_lookup_audit.py tests/test_ms5_lookup_controls.py tests/test_ms5_history_check.py tests/test_ms5_role_capacity.py
```
