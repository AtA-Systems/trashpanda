# Repeated copied-channel training lost the stock model’s one consistent repair

Owner: [COG-EXP-048](../../docs/research/record/COG-EXP-048.md) · [Evidence](../../docs/research/evidence/COG-EXP-048-evidence.md)

The [copied step-256 control](COG-EXP-048-copied-repeat.json) solved no full suite on these 24 two-module issues. Against [stock NF4 C14](COG-EXP-046-stock.json) it gained no issue, lost one and tied on 23. One discordant issue is too little to establish a general difference in consistent repairs.

| Model | Public plain / negative | Full plain / negative | Both lifecycle /12 | Both API /12 |
|---|---:|---:|---:|---:|
| Stock | 18 / 18 | 2 / 3 | 1 | 0 |
| Copied, four passes | 7 / 6 | 0 / 0 | 0 | 0 |

All 13 public successes failed hidden checks. On `ha-spool`, stock passed both ways. The trained plain answer left an empty chunk in the queue after a partial write; the negative answer advanced past the fully consumed chunk without removing it. Both failed the public queue-state assertion. On `ha-listeners`, the plain answer passed a one-shot callback example but removed persistent callbacks too. The exception propagation code did not fix that lifetime error.

The trained model produced 8,099 tokens with two capped responses, two format failures and two syntax failures. Generation took 1,448.96 seconds (5.59 output tokens/s including batch effects) versus 1,053.34 seconds for stock. Peak allocation was 11.00 versus 10.45 GiB. These are original answers, not iterative debugging. The comparison does not isolate repetition from the effects of training itself.
