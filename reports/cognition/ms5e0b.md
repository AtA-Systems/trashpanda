# MS5E.0b · A correct lookup can hide an invented premise

**22 December 2026 · Both prespecified language checks passed. Single-statement extraction remains unreliable in both languages.** [Protocol](../../docs/experiments/cognition-ms5e0b.md) · [Fields and counts](ms5e0b.json) · [Runner](../../scripts/ms5e0b.py) · [Symbolic tests](../../tests/test_ms5e0b.py) · [Offline error checks](../../tests/test_ms5e0b_report.py) · [E.0 review](ms5e0-review.md).

## What the frozen partners preserved

Each of three starts in **each language** recovered all 16 questions exactly. The table gives the result in every one of those six cells, not pooled observations. For each distinct passage the diagnostic crossed its unmodified predicted facts with every predicted query. A symbolic direct lookup measured whether the fields preserved the answer. No learned core or external tool ran.

| Passage shape | Exact premise multisets | Correct crossed lookups | Role |
|---|---:|---:|---|
| Positive then negative, distinct rooms | 896/896 | 14,336/14,336 | Required |
| Negative then positive, distinct rooms | 896/896 | 14,336/14,336 | Required |
| Six facts, matched support swap | 256/256 | 4,096/4,096 | Required paired control |
| Two negatives, distinct rooms | 896/896 | 14,336/14,336 | Diagnostic only |

All 128 six-fact pairs per cell preserved **both** full grids up to fact order and **all four** answers for the two changing items. For example, the black notebook and yellow notebook are both mentioned in both versions. One has a positive room and one has only two exclusions. Swapping the support reverses which notebook has a known room without changing the questions, mentioned items, word bag or total number of negatives. The third item carries an unrelated contradiction. A decision based on mention alone cannot follow the swap. This establishes the availability of the information, not that a future core uses it. Each pair uses adjacent rooms in a fixed cycle; the two-record probes instead cover all 56 ordered distinct room pairs. Do not infer arbitrary six-fact robustness.

## The singleton failure extends beyond Spanish

Each row uses 128 different passages (16 items × eight rooms). Every stated fact was present in slot one. When extraction failed, slot two contained exactly one extra positive `at` record, even after a negative statement. Columns D/M/V partition erroneous passages into duplicates, malformed extras and different well-typed extras. “Outside” counts the latter whose object/color combination was outside the 16 queried keys. Lookup checks are correlated **combinations**, not 2,048 independent samples. “False room” counts a room for an unmentioned key; “false conflict” counts conflict on the mentioned item. These two categories account for all lookup errors here.

| Start | Language | Sign | Exact /128 | D / M / V | Outside | Lookup correct /2,048 | False room /1,920 | False conflict /128 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 18001 | EN | + | 128 | 0 / 0 / 0 | 0 | 2,048 | 0 | 0 |
| 18001 | EN | − | 128 | 0 / 0 / 0 | 0 | 2,048 | 0 | 0 |
| 18001 | ES | + | 0 | 10 / 46 / 72 | 69 | 2,045 | 0 | 3 |
| 18001 | ES | − | 0 | 0 / 80 / 48 | 38 | 2,038 | 6 | 4 |
| 18002 | EN | + | 128 | 0 / 0 / 0 | 0 | 2,048 | 0 | 0 |
| 18002 | EN | − | 128 | 0 / 0 / 0 | 0 | 2,048 | 0 | 0 |
| 18002 | ES | + | 0 | 3 / 54 / 71 | 71 | 2,048 | 0 | 0 |
| 18002 | ES | − | 2 | 0 / 20 / 106 | 92 | 2,034 | 0 | 14 |
| 18003 | EN | + | 118 | 4 / 5 / 1 | 0 | 2,047 | 1 | 0 |
| 18003 | EN | − | 28 | 0 / 55 / 45 | 0 | 2,003 | 7 | 38 |
| 18003 | ES | + | 9 | 29 / 0 / 90 | 90 | 2,048 | 0 | 0 |
| 18003 | ES | − | 0 | 0 / 7 / 121 | 103 | 2,030 | 6 | 12 |

**Post hoc interpretation.** On positive Spanish passages 18002 scored 2,048/2,048 lookups with **0/128 exact grids**. Its 71 different well-typed extras all concerned keys outside the tested set. Even fully crossing the chosen keys cannot certify faithful extraction. In English 18003, “the black notebook is not in the study” produced an additional assertion that the yellow notebook was in the study. The original [Spanish challenge](ms5e0-review.md) exposed a real risk but did not establish a Spanish-only phenomenon. The position, polarity and out-of-key analyses were checked from retained slots after readout, not used for gating.

The absence of one-record locations in training is consistent with a learned expectation about how many records to emit. It does not establish that mechanism. Two-negative examples also lacked a standalone training counterpart and still passed. Wording, tokenization, key identity, number of statements, supervision and initialization remain possible contributors. The study changes the key set and room coverage relative to E.0, so differences between studies are not isolated treatment effects. No result measures an actual decision to suppress a tool call.

## Consequence and custody

Proceed to **design review only** for a bounded shared runtime using question-only input, genuine positive/negative pairs and six-fact mention controls. Do not edit singleton inputs into pairs, invent negatives, filter decoded premises or claim singleton support. A tool study still needs fresh keys, balanced controls, an explicit call/no-call decision and faithful keyed results. Both diagnostic key sets are spent. No tool qualification sets were drawn.

One deterministic x86_64 CPU readout (two Torch threads, 61.790 seconds including per-start observation writes, excluding loading and reduction). No retry, training, GPU or runtime edits. Baseline `2b89c19` plus the source pins in the JSON. All three original partner fingerprint sets matched and remained unchanged. Freeze `cef5235ecb74ed4254a675877f881e1f057e1818bd0f64d194ac178220b3b3e6`; ordered panel `b67f17ed4aad88c62e7798cca3714d78bc8b9523a2fe3fe5a7a6c178df84af86`. The sparse grids use zero-based slot indices, including every occupied slot. Unoccupied records are all-zero after canonicalization. No logits retained. The JSON also records software versions and counts by start/language/shape. Verify offline from the repository root:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m scripts.ms5e0b verify reports/cognition/ms5e0b.json
uv run --no-sync python -B -m pytest -q tests/test_ms5e0*.py
```

For a separately approved replication the runner accepts `freeze` then `probe` with the same four path arguments as [E.0](ms5e0.md), using a fresh destination. Do not rerun to regenerate the report.

### Publication metadata amendment

The original freeze above used an absolute checkout path for the runner. A clean-directory replay rejected that path. For publication only, the source key is now `scripts/ms5e0b.py` and the runner uses that relative path. The JSON `freeze` is the **portable replay seal**, not the pre-inference seal: `00684b27b537004a551b699a1ac12747900d8502cee25f4643871a01c0ca81ee`. Original runner SHA-256 `b9d3ea811b73ed1fcda8f454b51eb44dc2cc6735af13f813cfb0f4410f125f23`; original result file SHA-256 `04067eff1d249d03bb6221c5c801678f9a1e2f31ab6222a58cfbd4c2efc12374`. Only that source entry and the dependent seal changed. The original and published raw observations and statistics have identical canonical hashes, checked in the offline report test. No new inference or selection.
