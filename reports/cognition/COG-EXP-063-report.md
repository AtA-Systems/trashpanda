# Local CPU repair diagnostic

Owner: [COG-EXP-063](../../docs/research/record/COG-EXP-063.md)

## Step 18,432

The snapshot passed 4/24 public checks and 0/24 full repairs. All four public successes failed hidden assertions. The other 20 failed public assertions. All 24 outputs met the format requirement. No caps; 1,815 generated tokens in 281.43 seconds on 27 December 2026.

The host exposed two Intel Core i9-10900KF CPU cores, with one low-priority inference thread. Seed 42, FP32 arithmetic, batches of eight. This previously seen panel measures single-function debugging, not the overall ability of the final training endpoint.

## Matched CPU stock comparison

| Arm | Public /24 | Full /24 | Tokens | Generation seconds |
|---|---:|---:|---:|---:|
| Stock | 5 | 1 | 1,168 | 148.27 |
| Step 18,432 | 4 | 0 | 1,815 | 281.43 |

Stock had 19 public assertion failures and four hidden assertion failures, no caps and no invalid formats. Thirteen answer texts were identical. The same four tasks passed only public tests in both arms. The snapshot gained no full repairs, lost one, and shared 23 full failures with stock.

On `cheapest_slot` the only code difference was the direction of the price comparison. Stock kept the cheaper window. The snapshot kept the more expensive one, failing even the public example. In a shared failure, both passed the public path example but failed hidden checks; the snapshot discarded unresolved parent components.

The [057 T4 control](COG-EXP-057-report.md) passed seven public and two full repairs; only 20 of the 24 stock texts match across protocols. Hardware, libraries, projection implementation and batch size differ. Use the CPU control for this contrast. A single discordant repair on a reused, low-scoring panel cannot establish a general decline or predict the final endpoint.
