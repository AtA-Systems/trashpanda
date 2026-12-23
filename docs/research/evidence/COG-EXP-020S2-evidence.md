# S2 · Check preparation and calibration without GPU compute

Owner: [COG-EXP-020S2](../record/COG-EXP-020S2.md)

[Report and reuse conditions](../../../reports/cognition/COG-EXP-020S2-report.md) · [Machine receipt](../../../reports/cognition/COG-EXP-020S2-t4.json) · [Protocol](../../experiments/COG-EXP-020S2-protocol.md) · [Decision](../record/COG-J-069.md)

## Preparation screen

[Decision and reservations](../record/COG-J-070.md) · [Screen results](../../../reports/cognition/COG-EXP-020S2-report.md#preparation-screen). Run offline fixtures from the repository root:

```sh
uv run --no-project --with zstandard==0.26.0 --with tldextract==5.4.0 --with pytest python -m pytest -q tests/test_ms6_s2_prepare.py
```

For authorized private replay, supply a restricted directory `$CACHE` with the [pinned maps](../../experiments/COG-EXP-020S2-protocol.md#corpus-and-sampling) named `eng.map` and `spa.map`. The runner selects the first shard per score by hashing the full language code (e.g. `eng_Latn`) and shard URL as specified. With permission to fetch those prefixes, use:

```sh
umask 077
for lang in eng spa; do
  for score in 5 6 7 8 9 10; do
    mib=10
    case "$lang-$score" in spa-9) mib=20;; spa-10) mib=30;; esac
    uv run scripts/ms6_s2_prepare.py "$CACHE" --fetch "$lang" "$score" "$mib"
  done
done
uv run scripts/ms6_s2_prepare.py "$CACHE" --review "$CACHE/replay"
sha256sum "$CACHE/replay/"*
```

With cached prefixes, skip the fetch loop. Compare these SHA-256 digests before using any ratings:

| Private file | Digest |
| --- | --- |
| eng.jsonl | `52ee3eb61c33c7fc74bf465b461297f788f205d4718772b0585616221e49f2e5` |
| spa.jsonl | `814e0e9a9ada1a065d42d4e9f58d810070aa36f1cebcc82cd04e5e28025c4de3` |
| sources.json | `1fff6401227647efaa907e5813e0b32a6e59e0af5a5f7da1df99cf1cce104fb9` |
| eng-ratings.json | `12ac231fbe832f6d60aa3331ac29331a7123fe1e60d0905ef54a282edfdb084f` |
| spa-ratings.json | `0ca8b55c632218d6af05f39f11aaa0d5e139428b119a27fe08df87d9ee72e55c` |

With both original private rating arrays alongside the regenerated rows, run `uv run scripts/ms6_s2_prepare.py "$CACHE" --assess "$CACHE/replay"`. Expected: the reported counts and exit 1 (gate not met). Each array maps zero-based document numbers to usable, news, explanation and public booleans, a reason, and for Spanish a region. The program checks sample structure, hashes, publisher partition, counts and thresholds. It does not reproduce subjective judgments from text. No raw text, private labels or URLs for individual pages are released.

## T4 calibration

The calibration used source revision `b2328d19be859e9c0c5e3851913e61d65b7b02eb`. With the corresponding runner and the published receipt in a checkout with PyTorch installed, use a CPU:

```sh
sha256sum reports/cognition/COG-EXP-020S2-t4.json
python scripts/bench_ms6_s2.py --verify reports/cognition/COG-EXP-020S2-t4.json
OMP_NUM_THREADS=1 python -m pytest -q tests/test_bench_ms6_s2.py
```

Expected receipt SHA-256: `d44cc8480a267e9051aba619cb057dc4f7377400e90238635c5b596559760b9c`. The receipt includes controller setup and execution durations; the report separately records teardown. The verifier matches the runner hash, model and batch configuration, both roles, recorded restart digests, FP16 loss tolerance, memory headroom, skip counts and throughput arithmetic. It does not execute a GPU kernel or prove a cross-session restore. The synthetic state itself was discarded.

For interpreting the receipt, `config` is effective batch, context, microbatch, warm-up count, measured updates and window updates, in order. `reference` and `replayed` cover model, optimizer, loss scaler, step, role and RNG state after update 131. The fixture and learning rate are derived from the step. The independent child loaded update 130 and reproduced the next update. Do not rerun the calibration simply to verify the stored numbers.
