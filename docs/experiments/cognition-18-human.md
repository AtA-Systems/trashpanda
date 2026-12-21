# MS4 / 18 — public human QA diagnostics

**External diagnostic bank only.** Never train, select, tune or certify on these
items. Public exposure and model contamination are possible. This is not the
independent-writer 18E test. The two samples are unpaired, answerable, extractive
and monolingual; they do not measure translation, abstention or bilingual answer
quality. Do not treat questions sharing a passage as independent contexts.

## Sources and limits

- [PlanTL-GOB-ES/SQAC card at f9928e8819596a601b8887cc5f8598b15d589a82](https://huggingface.co/datasets/PlanTL-GOB-ES/SQAC/blob/f9928e8819596a601b8887cc5f8598b15d589a82/README.md),
  `dev.json`. SEDIA © 2022, curated by BSC TeMU (MarIA: Spanish Language
  Models). Native speakers were commissioned to write questions on Spanish
  passages following adapted SQuAD guidelines, not to translate SQuAD questions.
  The card attributes Spanish Wikipedia to [BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/),
  Wikinews to [BY 2.5](https://creativecommons.org/licenses/by/2.5/), and AnCora
  newswire/literature to [BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  **License discrepancy:** card metadata says [BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
  licensing prose says BY 4.0. Do not infer a blanket attribution-only grant.
- [rajpurkar/squad card at 7b6d24c440a36b6815f21b70d25016731768db1f](https://huggingface.co/datasets/rajpurkar/squad/blob/7b6d24c440a36b6815f21b70d25016731768db1f/README.md),
  `plain_text/validation-00000-of-00001.parquet`. Rajpurkar et al. (2016),
  crowdworker questions on English Wikipedia; card metadata and prose agree on
  [BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). All 10,570 rows
  matched [Stanford dev v1.1](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json)
  in order, including IDs, titles, passages, questions and ordered answer spans.
  The reference URL is mutable; its bytes are pinned by SHA-256.

These are source-language collections, not proof that every passage was first
written in that language or by a native speaker. Contributor identities, English
annotator nativeness, individual edit histories and prior translations are not
verified. Preserve IDs, titles, source labels, credits and share-alike terms.
Keep locally; resolve conflicting terms and article-level attribution (including
Wikipedia contributor histories) before considering redistribution. The import
subsets and restructures records without translating or editing text.

## Replay and evidence

From the repository root with the project's datasets and test extras installed
(run used CPU, Python 3.12.3, PyArrow 26.0.1):

```sh
uv run --no-sync python -B scripts/s18_human.py --fetch
uv run --no-sync python -B scripts/s18_human.py  # offline replay
uv run --no-sync python -B -m pytest -q -p no:cacheprovider tests/test_s18_human.py
```

Five public inputs, no authentication or remote code. The initial pull used
stdlib HTTPS; `--fetch` fills missing files in `runs/s18-human/raw/` with the
same URLs. Each body is capped at 8,000,001 bytes read, rejecting over 8 MB;
all cached or fetched bytes must match pins before parsing. The five retained
inputs total 8,090,704 bytes, excluding small discovery API/card probes.
`runs/s18-human/manifest.json` records URLs, revisions, hashes, bytes, credits,
usage, selection counts and output hashes. The replay test skips without local
inputs or PyArrow; it ran here (8 tests passed, none skipped).

Reject duplicate/blank IDs at import. Exclude blank contexts/questions, absent
answers or any invalid reference. All answers, including repeated annotations,
must match exact unnormalized Python Unicode slices at zero-based nonnegative
`answer_start` offsets. No offset repairs. Sort eligible questions ascending by
SHA-256 hex of UTF-8 `ms4-18-human-v1:<language>:<id>`, then ID. Take the first
100 or all if fewer. No randomness, context balancing or score-based filtering.

| Bank | Input | Rejected | Selected | Distinct passages | Answer spans |
|---|---:|---:|---:|---:|---:|
| `prepared/s18-human/es.jsonl` | 1,864 | 0 | 100 | 92 | 100 |
| `prepared/s18-human/en.jsonl` | 10,570 | 0 | 100 | 97 | 326 |

Spanish questions: 42 Wikipedia, 36 Wikinews, 22 AnCora. English: 100 Wikipedia.
`tests/test_s18_human.py` pins both JSONL digests and rechecks emitted spans.
