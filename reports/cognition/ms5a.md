# MS5A · Can the installed reader support a transitive core swap?

**21 December 2026 · Failed feasibility screen, not a failed swap.** [Frozen plan](../../docs/research/ms5-preflight.md) · [Measurements](ms5a.json) · [Decision](../../docs/research/record/COG-J-042.md)

Both language encoders recovered single comparisons, but neither preserved all supplied premises on **any** multi-comparison input. Independently, the installed core never returned ‘not specified’ when given correct indirect graphs. No second core was fitted. These observations apply to the categorical 18B parents, not all possible MS4 language components.

## Both members correct, out of 64 world pairs

Each triplet is starts 18001 / 18002 / 18003. Structured means the installed core on correct records, not a text result. Joint requires the exact unordered facts and query. Generated English and Spanish correctness agreed within each input route; columns below require both. Each start, family and applicable route needed ≥52 independently, plus perfect supplied-meaning decoding.

| Change | Joint, either input | Structured | EN → both | ES → both |
|---|---|---|---|---|
| Direct reversal | 64 / 64 / 64 | 52 / 17 / 8 | 52 / 17 / 8 | 52 / 17 / 8 |
| Decisive edge | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Reconnect endpoints | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Irrelevant edit | 0 / 0 / 0 | 38 / 31 / 29 | 19 / 20 / 15 | 26 / 19 / 20 |

Queries alone were 64/64 in every cell. All six decoders generated all 35 supplied meanings exactly. No output was rejected. Descriptive 95% Wilson intervals are 0–5.66% for 0/64 and 94.34–100% for 64/64; the JSON includes intervals for every observed count, all four routes, and predicted-field rules. Worlds repeat across languages and starts. These are controlled familiar constructions; direct examples may overlap training.

## Where information went missing

- **Before the core:** on the 128 decisive-edge passages, Spanish emitted just one fact on 128 / 128 / 128 passages and English on 128 / 127 / 96. Even when two records appeared, they never contained both correct premises. On the reconnect pairs a deterministic path rule on predicted fields scored 0 / 0 / 1 in English and 4 / 3 / 0 in Spanish. A high direct-lookup score can simply mean too little evidence survived to return a name.
- **With perfect inputs:** on decisive-edge passages all three cores returned names on all 128 items, including underdetermined forks. On the 64 valid chains, 22 / 20 / 19 names matched the implied answer. These are individual coincidences, not evidence of reliable inference. Direct reversal also exposed large start variation without any extraction errors.
- **Interpretation:** single-comparison training with a named answer is consistent with both failures, not proof of their cause. The schema itself round-tripped every supplied graph. More slots or a larger model are not indicated by this test alone.

The JSON `diagnostics` are member-level decompositions, not additional gates. `lost_premise` means at least one supplied fact was absent; `reversed_roles` counts any reversed participant pair with the same predicate; `added_correct_conclusion` means lookup with the true query could recover the implied name directly from predicted records on an indirect chain. `first_matches_transitive` uses only the first member per pair.

## Provenance and checks

One standard CPU-only Colab runtime (Intel Xeon 2.20 GHz), two Torch threads, Python 3.13.18, Torch 2.14.1+cpu, tokenizers 0.23.3. Generator seed 19001. The owner changed the host before scoring; the 30-minute cap stayed fixed. Runner time 15.44 s, approximately 80 s including provisioning and verified download through release. No accelerator, training, retries, incomplete cells or prior evaluation files. A local dry run used random weights only. The controller restored generation 22 once, checked all 534 state tensors against prior pilot fingerprints, and transferred only the three required checkpoints, manifest, tokenizer, code and plan. No mounted Drive. Hashes checked before and after transfer; unchanged model tensors verified after evaluation. The controller rechecked all paired scores from the returned records. Raw outputs are retained separately, not part of the public extract.

Base `68780a107e930848f2e23cf3f4645a4846bc1708` plus the following frozen SHA-256 inputs:

```text
c34f411065f134362aad44e8db7069d6e6c2dda0d4be5ad8ced7d57ba4b0ef5a  scripts/ms5_worlds.py
b81d3f4ed07ab814bdf4b6b4c1a4e769719a572ba1879e2294e3d55dec2149ef  scripts/run_ms5a.py
d1cd6f61537ffa4d445980ad4fc697dc1bed922408d543adf6a15569a702ed53  docs/research/ms5-preflight.md
```

Offline checks from the repository root:

```sh
PYTHONPATH=.:src uv run --no-sync pytest -q tests/test_ms5_worlds.py tests/test_run_ms5a.py
```

For **separately authorized** replication only, `INPUT` must contain the exact grounded-v2 `manifest.json`, original UTF-8 `tokenizer.json` from the stream and three `g22-<seed>-categorical.pt` files. The [runner](../../scripts/run_ms5a.py) checks their digests. They do not ship with the repository. `OUTPUT` must not exist. Time and runtime versions may differ; compare measurements, not elapsed time.

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m scripts.run_ms5a "$INPUT" "$OUTPUT"
uv run --no-sync python -B -m scripts.ms5a_report "$INPUT" "$OUTPUT"
```
