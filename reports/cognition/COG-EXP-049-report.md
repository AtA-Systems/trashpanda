# Diverse LoRA did not improve independent maintenance repairs

Owner: [COG-EXP-049](../../docs/research/record/COG-EXP-049.md) · [Evidence](../../docs/research/evidence/COG-EXP-049-evidence.md)

[Diverse LoRA](COG-EXP-049-lora-wide.json) passed 19 public checks but failed every full suite. The lower [validation loss](COG-EXP-047-report.md) on a different panel did not translate into an advantage over [stock](COG-EXP-046-stock.json) here. At issue level LoRA gained none, lost `ha-spool` and tied on 23 (exact two-sided p = 1). One discordance does not establish a general difference or equivalence.

| Model | Public plain / negative | Full plain / negative | Both lifecycle /12 | Both API /12 |
|---|---:|---:|---:|---:|
| Stock NF4 C14 | 18 / 18 | 2 / 3 | 1 | 0 |
| LoRA diverse 256 | 8 / 11 | 0 / 0 | 0 | 0 |

On `ha-spool`, both LoRA answers repeated standard-library imports in the second module until the output cap. Neither supplied a complete pair of modules. On plain `ha-listeners`, removing the callback before calling it satisfied the public one-shot example, but also removed persistent listeners. The public check did not distinguish those behaviors.

LoRA generated 11,954 tokens in 1,918.79 seconds (6.23 tokens/s across batches), versus 7,992 in 1,053.34 seconds for stock. Peak allocation was 11.00 versus 10.45 GiB. Six outputs hit the cap. Full outcomes were 25 assertions, 17 runtime failures, six format failures and no syntax failures. All 19 public passes failed hidden checks. This compares a trained system with stock, not diverse versus repeated LoRA.
