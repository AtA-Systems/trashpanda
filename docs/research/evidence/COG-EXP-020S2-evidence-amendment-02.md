# S2 · Replay the full-document screen without hosted inference

Owner: [COG-EXP-020S2](../record/COG-EXP-020S2.md)

Amends: [COG-EXP-020S2](../record/COG-EXP-020S2.md) · [Selection rule](COG-EXP-020S2-evidence-amendment-01.md) · [Results](../../../reports/cognition/COG-EXP-020S2-report.md#full-document-curation-screen) · [Decision](../record/COG-J-072.md)

The rule was recorded at `d5638df6c30a377966c714a692a204dee3619149`. Offline replay code: `f40679a852679acb44ccc4b4e24352671f44df9f`. Use the portable runner from the repository root. Synthetic tests require no private inputs:

```sh
uv run --no-project --with tldextract==5.4.0 --with zstandard==0.26.0 --with pytest python -m pytest -q tests/test_ms6_s2_prepare.py tests/test_ms6_s2_curate.py tests/test_ms6_s2_overlap.py tests/test_ms6_s2_pack.py
```

## Authorized private replay

Use the private archive (SHA-256 `b9b3cd91be97b618bf6fe7e2d05ba183849d33243f8be1902e98caab1d445f84`). Its 147 payload entries are indexed by `sha256.json`. The off-controller copy matched the original byte-for-byte. The archive contains panel articles, pinned maps, source receipts, per-batch decisions, first-panel exclusions and final counts, not the raw shard cache. Do not redistribute it.

Set `ROOT` to the unpacked directory. Set `CACHE` to a restricted directory with the two files from `maps/` and the corresponding compressed prefixes. Each `panel/*-receipt.json` maps consumed shard URLs to byte lengths and hashes under `prefixes`. Cache filenames concatenate the last two URL components without a separator. For permitted reacquisition only, use the [prefix fetcher](COG-EXP-020S2-evidence.md#preparation-screen) with the required length rounded up to whole MiB. Never trust changed source prefixes.

```sh
uv run --no-project --with tldextract==5.4.0 --with zstandard==0.26.0 python -m scripts.ms6_s2_curate "$CACHE" "$ROOT/first" "$ROOT/panel" "$ROOT/decisions"
```

Expected exit **3** (valid replay, failed gate), not a Python exception. Replay rechecks prior exclusions, eligible order and the consumed prefix hashes, regenerates request keys from model name and full prompt, validates decision alignment and recomputes the gate. It uses 20-document or 96,000 UTF-8-text-byte batches, whichever limit is reached first. A possible one-document lookahead is included in the source receipt. It does not ask a model to reproduce judgments, clear cross-language stories or establish training readiness.

| Private object | SHA-256 |
| --- | --- |
| Six `panel/*-receipt.json` files in filename order, concatenated | `9dc3c75edbe7d8f9e7f78e83d7597c17f8f1227d46e8bbd751ed2d92d8887390` |
| 125 `decisions/*.json` files in filename order, concatenated | `cafeeee1ed91b1715f7acc70c91d65da52411c555d8d470e4554957b92be6aa5` |
| `panel/eng.jsonl` | `2c3d52ef764997e3be833437c9dafb39e217785bdefea46c36cb0a6e57265d2e` |
| `panel/spa.jsonl` | `08fc23266d07e738f1629946ce762e097a16cc1a907018ff6d3854a2bb4b2f03` |
| `panel/gate.json` (also pins individual rating arrays) | `ecc02decb41e06293fb4ea324e11358ad327f4bfe3152cbafd4f09f11ae32506` |
