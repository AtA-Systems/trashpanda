# Neither coder solved a second-panel issue

Owner: [COG-EXP-041](../../docs/research/record/COG-EXP-041.md) · [Protocol](../../docs/experiments/COG-EXP-041-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-041-evidence.md)

**Both stock deployments solved zero of twelve issues under both wordings.** Neither passed a full suite even under one wording. The 30B comparison had zero wins, zero losses and twelve ties. This floor prevents ranking the models on full passes. No repairs or trained variants enter the comparison.

| First answers | Public plain / negative | Full plain / negative | Hidden failures | Format failures | Caps |
| --- | --- | --- | --- | --- | --- |
| 14B NF4 | 4 / 5 | 0 / 0 | 9 | 0 | 0 |
| 30B IQ3_XXS | 3 / 4 | 0 / 0 | 7 | 0 | 0 |

Six 30B public passes failed hidden assertions and one encountered a runtime error. The first was plain handle cleanup. The answer closed handles in reverse order and continued after close errors. But it assigned the list of acquired handles only after every factory returned. If a later factory raised, the cleanup routine still saw an empty list and missed earlier acquisitions. Raising a cleanup error could also obscure a failure in the work itself. This example concerns error handling across modules, not truncation.

One first answer failed syntax. The server started in 174.25 s. The 24 requests took 231.12 s for 5,617 generated tokens including stops. Peak sampled GPU use was 12,102 MiB. These previously inspected tasks are not an independent estimate of general software engineering performance.
