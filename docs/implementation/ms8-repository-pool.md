# Building a broad pool of Python repository edits

This is data preparation, not a training protocol. Unlike the [single-function corpus](ms8-corpus.md), these records capture changes to existing Python files. They do **not** contain complete repository checkouts, independently verified repairs or necessarily even correct edits. The unit is a candidate, not a lesson.

## Inputs and storage

Use the Python portion of BigCode [CommitPackFT](https://huggingface.co/datasets/bigcode/commitpackft/tree/fc56fe33c030c6daa414c2b112c932b8eed085e6) and [CommitPack](https://huggingface.co/datasets/bigcode/commitpack/tree/5eee2c845bf88dbffcafedb6e80d2a72a43fe575). See [OctoPack](https://arxiv.org/abs/2308.07124). The first is a filtered subset of the second. Do not count them as independent sources. The dataset cards label the collections MIT; each record also carries a separate repository license label. Only MIT, ISC, Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC0-1.0 and Unlicense labels enter this pool. A label is not proof of the rights or license of a particular file.

Use a fresh ignored directory, Python 3.13, curl, zstd and a single writer. Eighty raw shards plus the filtered file require roughly 42 GB of network reads, not 42 GB of local storage. The collector streams one shard at a time and keeps a disk reserve. Do not publish the candidate records, repository identifiers, commit text or local indexes. Treat them as untrusted data. The scripts never run their contents.

```sh
umask 077
d=prepared/corpus-breadth
uv run --no-project python -m scripts.ms8_repository_pool "$d/pool" --shards 80
uv run --no-project python -m scripts.ms8_repo_families "$d/pool"
uv run --no-project python -m scripts.ms8_repo_audit "$d/pool" --shards 80 > "$d/audit.tmp" && mv "$d/audit.tmp" "$d/audit.json"
```

For a smaller independent check use `--shards 0` in both commands in a separate directory. That processes only CommitPackFT. Raw file selection advances by 97 modulo 458 from sorted index zero without replacement. The sequence is deterministic, not a representative sample. The [collector](../../scripts/ms8_repository_pool.py) pins revisions and checks each file against the revision's LFS size and SHA-256. Only after successful verification does it publish a compressed shard and receipt. Resume by repeating the same command. Existing receipts and compressed hashes must match. If interrupted, finish collection before building an index. Never mix source snapshots or use a stale index after changing the input pool.

## What breadth means here

Keep nonempty, changed Python pairs with a subject and identifiable commit. Limit the combined source to 32,768 UTF-8 bytes, subject to 512 characters and aliases to 32; skip raw rows over 1 MiB. This excludes additions, deletions, many large projects and long changes. No claim of random sampling or coverage of all software engineering work.

The [family builder](../../scripts/ms8_repo_families.py) links co-listed repositories, shared case-insensitive repository names regardless of owner and matching whole-file content on either side after whitespace folding. Content links require at least 512 non-whitespace characters and at most ten distinct repository names per digest to limit boilerplate merging. Group before deduplication. Keep unique commit IDs and normalized before/after pairs, then at most 32 per family using deterministic hash order. Assign entire families to 90/5/5 train, development and holdout buckets by hash, not by row. Actual fractions vary. Family IDs are relative to this snapshot. Common names can merge unrelated projects; renamed forks, modified copies, upstream dependencies and short fragments can escape these checks. Whitespace folding can conflate different Python semantics. These are provisional buckets, not a clean evaluation panel.

`families.tsv` maps each retained commit to its family, provisional split, compressed shard and one-based decompressed line. `families.json` records grouping and rejection counts. The [audit](../../scripts/ms8_repo_audit.py) checks the pinned inventory, compressed digests, row references, counts, uniqueness, repository-name isolation, family cap and split assignment. `test_path` and `fix_subject` are overlapping filename and message heuristics, **not** evidence that a test ran or a bug was fixed.

## Reproduction checkpoint for the 80-shard recipe

The 81 inputs including CommitPackFT total 42,071,281,510 bytes. One interrupted transfer was discarded and resumed at the same pinned shard. Of 1,152,045 source rows, 620,042 entered grouping, 607,444 survived deduplication and 425,410 survived the family cap. Expected `families.tsv` SHA-256: `1152796a1cd6ebfec0b48f63387401df42e729c94357c0424b74874bf8ece7bc`.

| Provisional bucket | Family groups | Candidate edits |
|---|---:|---:|
| Train | 72,973 | 382,526 |
| Development | 4,166 | 22,044 |
| Holdout | 4,041 | 20,840 |

The training bucket includes 70,287 fix-like subjects and 34,697 test-like paths. In 5,106 training candidates the two sides match after whitespace folding. No behavioral verification has been performed. These numbers measure acquisition and grouping, not usable training volume.

## Before training

Review provenance, permissions, notices, opt-outs, secrets and personal data. Check the actual commit, its parent, dependencies and upstream lineage. Exclude evaluation projects, related families, near-duplicates, and matches to benchmark prompts, solutions and existing lessons across splits. Rebuild split assignments if links change before freezing a snapshot. A commit subject can describe the answer rather than the task; derive prompts without leaking the reference patch. Verify failures and repairs independently in isolation, with regression checks and no native fallback. Count verified exercises and supervised tokens only after those gates. Nothing here authorizes training or running downloaded code.
