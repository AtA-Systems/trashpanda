# One citation application, two independently trained English readers

Owner: [COG-EXP-020S2K](../../docs/research/record/COG-EXP-020S2K.md)

**The configuration-only swap worked.** Each reader delivered 21 exact citations for 24 direct questions. The two sets were not identical. MiniLM identified the JAXA astronaut by name alone where DensePhrases included the title. DensePhrases found the latest possible contract end date where MiniLM selected the base term. No consumer change, fallback, training or correction was needed.

[Protocol](../../docs/experiments/COG-EXP-020S2K-protocol.md) · [Developer example](../../examples/README.md) · [Evidence and receipts](../../docs/research/evidence/COG-EXP-020S2K-evidence.md)

## What to choose

**MiniLM** is the practical starting point here for a small CPU application where some questions lack support. It declined 11 of 12 absent facts, but also declined a supported display date. Asked how many days Crew-11 would spend aboard the station, it quoted “July/early August”, a launch window. Do not interpret a quote as validation or a refusal as proof of absence.

**DensePhrases** fits applications that want a candidate passage span for review and can reuse passage states across questions. It answered the contract end-date pair correctly in both wordings. It also supplied a quote on all 12 absent facts: for example, it attributed the map to Paul Revere by quoting the cartoonist’s name. It has no rejection mechanism here. Reuse reduced its own follow-up latency but did not make it faster than MiniLM on this workload.

## What changed when the reader changed?

The runner changed only the configured ID. Both receipts match on freeze commit, ordered requests, runner, consumer, adapter module, common settings and environment; the loaded IDs and pinned weights differ. All 48 requests per reader completed. MiniLM returned 36 quotes and 12 declared refusals; DensePhrases returned 48 quotes. **All 96 responses replayed exactly** without weights. A separate check recomputed passage hashes, slices, citation metadata and exact hits from the original requests and key. No integration defects.

| Frozen measure | MiniLM | DensePhrases |
|---|---:|---:|
| Direct exact | 21/24 | 21/24 |
| Shared direct: names / dates / quantities (each of 4) | 4 / 2 / 4 | 3 / 3 / 4 |
| Paraphrase exact | 9/12 | 6/12 |
| Shared and paraphrased both exact | 7/12 | 6/12 |
| Both documents exact for the same shared question | 4/6 | 4/6 |
| Both direct questions exact on one document | 9/12 | 9/12 |
| Supported: exact / nonmatching quote / declined | 30 / 5 / 1 | 27 / 9 / 0 |
| Unsupported: quoted / declined | 1 / 11 | 12 / 0 |

### All six paired traces

Adjacent a/b rows share one question. Columns show the two expected direct answers. Each reader cell gives **shared, second, paraphrase** in that order (✓ exact range, × otherwise), then the response to the absent fact. A quote in that last position is not a supported answer.

| Document | Shared target | Second target | MiniLM | DensePhrases |
|---|---|---|---|---|
| name1a | Takuya Onishi | Anne McClain | ✓ ✓ ✓ / decline | × ✓ × / quote |
| name1b | Kimiya Yui | Zena Cardman | ✓ ✓ ✓ / quote | ✓ ✓ ✓ / quote |
| name2a | Jack Hathaway | Andrey Fedyaev | ✓ ✓ × / decline | ✓ ✓ ✓ / quote |
| name2b | Shubhanshu Shukla | Tibor Kapu | ✓ ✓ ✓ / decline | ✓ ✓ × / quote |
| date1a | September 27, 2026 | Constitution Day | × ✓ ✓ / decline | × ✓ × / quote |
| date1b | August 28, 2024 | Paul Revere | ✓ ✓ × / decline | ✓ ✓ × / quote |
| date2a | Nov. 29, 2031 | Florida | × ✓ ✓ / decline | ✓ ✓ ✓ / quote |
| date2b | Sept. 30, 2030 | Cleveland | ✓ ✓ ✓ / decline | ✓ ✓ ✓ / quote |
| quantity1a | 84.7 | 37 | ✓ ✓ ✓ / decline | ✓ ✓ × / quote |
| quantity1b | 85.4 | 90,300 | ✓ ✓ × / decline | ✓ ✓ × / quote |
| quantity2a | 21.7 percent | 14.3 | ✓ × ✓ / decline | ✓ × ✓ / quote |
| quantity2b | 6.1 percent | $1.52 trillion | ✓ ✓ ✓ / decline | ✓ ✓ ✓ / quote |

For example, switching from the planting intentions report to the acreage estimate changed both readers’ soybean answers from 84.7 to 85.4. On the same second passage, asking how many farm operators were surveyed changed both answers to 90,300. The paraphrase elicited extra units from both.

**Exact boundaries matter.** “Mission Specialist Takuya Onishi” and “14.3 million” contain the requested value but exceed the frozen name-only or number-only range. Both readers quoted the entire September display interval rather than just its last day. These are different from choosing the wrong fact: DensePhrases gave the end of the whole exhibition rather than the first selection on a paraphrase. MiniLM recovered the contract extension date on rewording. No post-hoc scoring changes.

## Cost on this host

| One process per reader | MiniLM | DensePhrases |
|---|---:|---:|
| Weight file bytes | 133,466,376 | 1,299,998,782 |
| Cold reader load including pin verification | 1.27 s | 5.70 s |
| Median first question per document (12) | 447 ms | 1,281 ms |
| Median follow-up question (36) | 453 ms | 512 ms |
| Peak RSS (KiB) | 614,444 | 1,749,496 |
| Peak cached passage tensor bytes | 0 | 807,936 |
| Load through reader release | 22.93 s | 40.01 s |

DensePhrases retains one exact passage, reused for the next three questions; bytes exclude text, offsets and Python objects. MiniLM re-encodes each pair. Different questions and OS cache state confound timings. No speed or scaling claim.

Linux x86-64, Intel Core i9-10900KF, two visible CPUs, two Torch threads, batch one, seed 11, deterministic evaluation. Python 3.12.3, Torch 2.15.0+cpu, Transformers 5.27.0. Local pinned files, Hub offline. MiniLM then DensePhrases, one process at a time, 2026-12-24 15:00:02–15:01:11 UTC (69.03 seconds including process startup and exit; 1,800-second cap). No interruptions, exclusions after freeze, retries or deviations.

## Scope and reproduction

Twelve 82–169-word US federal excerpts (NASA, National Archives, USDA NASS and BEA, 2024–2026). The separate pre-score review clarified the display and employer questions without changing any gold spans. Maximum inputs: 289 MiniLM tokens and 265 DensePhrases tokens, no truncation. These were new to local development, not guaranteed absent from pretraining. This small purposive English panel demonstrates whole-reader substitution, not population accuracy, shared hidden representations, bilingual operation, general reasoning or free-form generation.

Freeze: `dab9e3d2df9f020b84499e40a09189efff58f3b8`. Use the results checkout with that runner and SDK. To replay and compare without weights:

```sh
export PYTHONPATH=src
b=reports/cognition/COG-EXP-020S2K
out=$(mktemp -d)
for id in minilm densephrases; do
  cp "$b-$id.jsonl" "$out/$id.jsonl"
done
python -m scripts.ms6_s2k compare "$b-requests.json" --output "$out" --key "$b-key.json" > "$out/replay.json"
diff -u "$b.json" "$out/replay.json"
```

For an independent reproduction, follow the developer example’s pinned downloads and environment, use the frozen checkout with `$b-requests.json` instead of the fixture, and a fresh output directory. Run once per ID under a shared 30-minute deadline, stopping on failure. Compare against the separate key only afterwards. Timings are not expected to reproduce byte-for-byte. No weights redistributed; check each upstream release’s terms separately from the public-domain text basis.
