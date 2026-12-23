# S2 · Model-selected 10M and automatically filtered 100M

Owner: [COG-EXP-020S2](../record/COG-EXP-020S2.md)

Amends: [COG-EXP-020S2](../record/COG-EXP-020S2.md) · [Preparation scope](../record/COG-J-073.md) · [Filtered 10M and replay commands](COG-EXP-020S2-evidence-amendment-03.md) · [Decision](../record/COG-J-074.md)

These are private datasets, not training results. Each training stream has 20%, 50% and 30% of its UTF-8 source bytes from the three WDS bands. No training publisher has more than 1% of the bytes in its language. Both earlier audit panels were excluded. Full normalized documents and packed byte streams are different representations: only the latter have the exact stated sizes.

| Variant | Language and split | Bytes | Documents | Publisher domains | Stream SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| Luna 10M | English train | 9,994,240 | 3,345 | 2,747 | `65b9261c9a0836d9cd2f91b8569dfa095bf1b85ae5190a7e6f4d16c4966a3955` |
| Luna 10M | Spanish train | 9,994,240 | 3,589 | 2,390 | `8037f57a2435f5aa3cc438a06fb8e4f619f5b11aa3c24b55e1804ea3119a578a` |
| Luna 10M | English validation | 524,288 | 177 | 153 | `896081cbc3f8c8ef54b239f99f06ca74c1928113bde10c71de8052db36c25832` |
| Luna 10M | Spanish validation | 524,288 | 194 | 150 | `f02f57f28acb099dd747b05aa379b86ada1e6a216f3720fcfcbf2aacf7b3eb74` |
| Automatic 100M | English train | 99,942,400 | 32,942 | 21,526 | `36bd8a345efad1e66912e609304f2f4df922b1451fcb343402c00045fe42b31c` |
| Automatic 100M | Spanish train | 99,942,400 | 34,793 | 16,062 | `b46130cea0730fe29370e5f8423578f918af169209e2dfbcaf321cc21eaf9bd4` |

## Model-selected branch

Codex GPT-5.6 Luna selected ordinary coherent prose from complete articles, not rewrites. Batches were limited to 48 texts or 170,000 UTF-8 text bytes and used temporary indices, not source metadata. Ask for indices of usable articles and exclude substantive clutter, fragments, obvious translation, advertising, lists, private contact data, mixed languages, mirrors, benchmark material and fiction. Start with stricter typography, then consider other eligible prose. This branch is not the earlier panel or an independent quality estimate.

Of 23,308 different documents shown, Luna accepted 12,182. The initial selection was short after overlap exclusions. Fill from additional undecided documents while retaining earlier decisions. The 7,305 articles finally included all matched saved approvals. The controller logged 589 requests for 578 valid decision batches over about 47 minutes, 23,450,138 input tokens (5,422,080 cached) and 269,493 output tokens. These inference tokens are not dataset byte counts. Billing, hosted hardware and model sampling seeds were not observed.

For exact offline replay use the original 2,440 MiB of prefixes and the same extraction command as the filtered 10M. Supply `--tier 610 --selected "$IDS"` to the pack command. The private selection file is a sorted JSON array of SHA-256 strings from the four Luna manifests' document lists, compact separators, LF termination; its SHA-256 is `d6267cf43dfbfd2c321756084ac026908eb871c15ce5034b7a120ac987c1b914`. No model call is needed to replay the selection.

## Automatic branch

Use the extended prefix lengths and hashes from the corresponding private summary (13,312 MiB total) and `--tier 6100` with no selection file. The first larger pool ran short in the Spanish 5–6 band. The Spanish score-6 prefix was extended from 1,168 to 2,048 MiB with the old compressed and extracted prefixes verified unchanged. No additional hosted review for this extension. Linux CPU preparation used two logical CPUs on an Intel Core i9-10900KF host. No training seeds or GPU work.

The larger training files are under `100M/` inside the output folder. Their binary and boundary prefixes exactly match **automatic** 10M, not Luna 10M. Use the automatic 10M validation files at both sizes. Cross-language exact hashes and training versus validation domains were checked. The [limitations of the lexical screens](COG-EXP-020S2-evidence-amendment-03.md#replay) still apply.
