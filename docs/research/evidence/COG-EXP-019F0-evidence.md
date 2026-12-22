# MS5F.0a · Replaying the language screen

Owner: [COG-EXP-019F0](../record/COG-EXP-019F0.md)

[Report](../../../reports/cognition/COG-EXP-019F0-report.md) · [Portable receipt](../../../reports/cognition/COG-EXP-019F0.json) · [Protocol](../../experiments/COG-EXP-019F0-protocol.md)

From the repository root with project dependencies installed:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -B -m scripts.ms5f0a verify reports/cognition/COG-EXP-019F0.json
python -B -m pytest -q tests/test_ms5f0a.py tests/test_replay_ms5f0a.py
```

Expect both `plain` and `complete` false. Replay checks pinned sources and reconstructs the categorical wires and scores from saved argmax fields, masks, hashes and decoder tokens. The replay test separately rebuilds fixture tokens from the archived EB1 tokenizer, checks partner identities and counts collisions directly from raw field records. Neither command performs neural inference, measures timing or recreates logits.

- Plan pin: `6e85e8fcee8c93dfa8292cfdfd6d074256d7219f6a00a19ccf2e16ad9a4afd01`.
- Plan/traces/timing seal: `86bd9b539a064923883c66385827f3ad55515717a3c1a9a3c3e8abe2ba48a798`.
- Portable JSON SHA-256: `cfaeb2321c6643c084bb0a46f32f9d50b7eda0c65e10f7e42df55e00e93cd3bd`.

For an independently authorized reproduction only, [the runner](../../../scripts/ms5f0a.py) accepts `freeze` then `run` with the same new destination and `--input` (generation-22 manifest, tokenizer and categorical weights), `--encoders` (selected B.2B files) and `--c3` (locked equality reader files for identity checks). The [loader](../../../scripts/ms5d_eval.py) verifies the C.4 receipt. Use the reported environment with two CPU threads and a 300-second outer limit. Original raw files and frozen plan agreed with the portable receipt; no repeat of the spent screen is authorized.
