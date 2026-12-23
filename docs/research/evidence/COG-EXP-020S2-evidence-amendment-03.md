# S2 · Private training and validation files

Owner: [COG-EXP-020S2](../record/COG-EXP-020S2.md)

Amends: [COG-EXP-020S2](../record/COG-EXP-020S2.md) · [Decision](../record/COG-J-073.md) · [Source and byte schedule](../../experiments/COG-EXP-020S2-protocol.md#corpus-and-sampling)

## Filtered 10M

The two training streams use 610 updates of 16,384 original UTF-8 bytes each, and the separate validation streams use 32 updates each. Counts are source bytes, not conventional subword tokens or counts reported by hosted reviewers. Documents include those partially consumed at the cutoff. Numbers apply to the binary streams, not the larger JSONL files containing full articles.

| Stream | Bytes | Documents | Publisher domains | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| English train | 9,994,240 | 3,287 | 2,849 | `ec2348403a1e7650964619934e411a77aa6c2023d8a69e3e55c12426196ca76a` |
| Spanish train | 9,994,240 | 3,416 | 2,457 | `ab8d2a8ea438fc012901225bf1d2459bb36c078d742d9d190f12feaaafe51fc8` |
| English validation | 524,288 | 180 | 163 | `f6fe01e777a48deaefd316c100d7f5f4ee6cd41b60d386021dbed018ec627f40` |
| Spanish validation | 524,288 | 184 | 150 | `dc2f198bca76957162e6e0156056a451e6e8d6b84d8b645a0e2d9e358b5a9bc5` |

Built from the 12 cached prefixes (2,440 MiB compressed). No inference is required for this variant. The controller verified both private archives against off-instance read-back. No GPU, random sampling or model updates. The largest training domain supplied 0.42% of English and 0.98% of Spanish bytes.

## Replay

Use an authorized private copy of the two earlier panel directories, the [pinned maps](COG-EXP-020S2-evidence.md#preparation-screen), and the compressed prefix files identified by the private `summary.json` (URL, byte length and SHA-256). Use an empty output path. From the repository root:

```sh
umask 077
run() {
  uv run --no-project --with tldextract==5.4.0 --with zstandard==0.26.0 --with orjson==3.13.0 python -m scripts.ms6_s2_corpus "$@"
}
for lang in eng spa; do
  for score in 5 6 7 8 9 10; do
    run extract "$CACHE" "$POOL" "$lang" "$score"
  done
done
run pack "$POOL" "$OUT" "$FIRST_PANEL" "$SECOND_PANEL" --tier 610
```

After the original eligibility rules, exclude contact and markup signals, require at least 68% of characters in lines of at least 85 characters and at least 86% distinct lines. The automatic branch additionally requires the stricter whole-document structure filter in `scripts/ms6_s2_curate.py`. The selector interleaves score bins by source ordinal, retains separate training and validation publisher groups, excludes both audit panels and checks exact content, near duplicates and cross-group names with a persistent index. These lexical checks cannot certify story identity, translations, privacy or absence of leakage. They are not a substitute for the deferred research gates.

Use `scripts.ms6_s2_pack.verify` on each language and split to check metadata, layout, complete-document hashes, stream checksums, capacity for masking and byte budgets. The `.ends` files are exclusive attention boundaries in little-endian signed 64-bit integers. The JSON manifests map emitted fragments to their full documents. Do not concatenate the JSONL text to recreate a stream: unfinished documents resume in a later block of their own band.
