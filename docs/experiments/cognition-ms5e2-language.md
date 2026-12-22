# MS5E.2 · Retired-key language feasibility lock

One authorized local CPU check following the [symbolic audit](../../reports/cognition/ms5e2-symbolic.md). This is the **language gate only** of the [proposal](cognition-ms5e2.md), not an E.2 split, timing benchmark, learned policy, training or interchange. No future key, split or comparison material. No inference retries, substitutions, repair, slot filtering, rescoring with different weights or changing the decision rule. Preserve raw failures and stop expansion on any gate miss.

## Ordered fixtures

[Runner](../../scripts/ms5e2_language.py) · [Reducer](../../scripts/ms5e2_language_report.py) · [Tests](../../tests/test_ms5e2_language.py). Use only E.0b's retired four objects × four colors. Translate the symbolic representative by each of 16 offsets in object-major order, including both outside fault axes and eligible inside faults. Include same-object, bare, same-color and absent in that order. For every triple use all 12 S/A/B/C/D rows, both distance-one and distance-three regimes, both orientations and focal assignments and both fact orders. Rotate the six-position permutation by the offset index modulo six; keep its exact reverse. Carry over the symbolic controls, including all four C cells. For each distance scan room starts cyclically from offset index; take the first outside pair in cyclic combination order such that all six pairs among the four rooms are legal for all involved keys under 18A. Bare questions reuse the corresponding same-object distance-one choice. The fixtures are diagnostic, not balanced novel worlds.

Before inference require 9,216 distinct six-fact passages per language, 16 questions, 18,448 passage/question or bare cases and 217,296 version crossings. Require reversible untruncated 18B tokenization, and identical word and token bags but different token sequences on matched S/A/B/D and off-diagonal C edits. Padding to the observed maximum within each language and channel; batch size 64 except final partial batch. Deterministic enumeration, no sampling seed. Test joins, reversal, legal rooms, losses hidden by correct answers and wrong requests on synthetic predictions first.

## Observations, acceptance and custody

Pin the [E.1 archive](../../reports/cognition/ms5e1-traces.json.gz) for portable tokenizer and labels, the symbolic receipt and source hashes, this protocol, tests, both scripts, token tensors, ordered jobs and original MS5D preflight states. Use starts 18001–18003 with their own selected B.2B frozen encoders and original 18B decoders through the verified C.4 loader. Forbid every learned cognitive forward. Compare fingerprints before and after. CPU only, two Torch threads, deterministic algorithms, attention fast path off, 600 s after load and freeze verification including per-cell writes. Exclusive destination, exclusive start marker; no restart of a started readout. Keep partial output on interruption.

This is a **factorized diagnostic**. Predict passage and query channels separately, as in E.0b; retain uncanonicalized argmax IDs for all seven slots including unused fields and every query. Apply unchanged 18B codec for scoring. Probe both decoders once per start on each of eight room codes and two status codes, retaining generated IDs. Score every declared crossing offline with the direct evidence reference on predicted fields. No lookup when the local answer exists; otherwise use the predicted object/color literally. Same immutable fixture semantics as the symbolic run, including request-specific faults. A malformed request, incorrect key, unexpected answer outside the ten probes or omitted output cannot earn joint credit. The decoder check joins the saved generation for the actual resulting code, not the expected code. These are not live per-request calls or decisions by a trained tool specialist.

**All must pass in every start and language**, not by mean: 16/16 exact query fields; 9,216/9,216 exact premise multisets including multiplicity and absence of extras; 18,448/18,448 exact initial decisions and arguments; 217,296/217,296 correct meanings and both decoded texts, with exact fields and dispatch; 10/10 decoded supplied meanings per output language. Report initial suppressed and unnecessary calls separately from wrong keys; report exact grids by edit, omissions, extras and complete cases where bad fields left all observed decisions and outputs correct. Retain the original gate even if versions or languages disagree. A failed check blocks fitting, not grounds for silently revising the panel.

Only for a separately authorized replication with a new destination and verified weights:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -B -m scripts.ms5e2_language freeze "$MS5A" "$B2B" "$C3" "$DEST"
python -B -m scripts.ms5e2_language run "$MS5A" "$B2B" "$C3" "$DEST"
python -B -m scripts.ms5e2_language_report "$DEST/raw.json.gz" "$DEST/counts.json"
```
