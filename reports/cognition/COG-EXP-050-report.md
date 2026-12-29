# Neither curriculum produced a consistent repair at step 256

Owner: [COG-EXP-050](../../docs/research/record/COG-EXP-050.md) · [Evidence](../../docs/research/evidence/COG-EXP-050-evidence.md)

Stock solved one of 24 issues under both wordings. No trained configuration did. The only trained full pass on an individual prompt was a diverse copied-channel answer that stock missed. This study tested final-layer replacement and additive adapters, not direct multilayer edits of the pretrained model.

## LoRA at step 256

[Diverse LoRA](COG-EXP-049-lora-wide.json) passed 19 visible checks versus five for [repeated LoRA](COG-EXP-050-lora-repeat.json). Every one of those public successes failed a hidden check. Both scored zero on the primary endpoint: 0 wins, 0 losses, 24 ties, exact two-sided p = 1. No answer was text-identical across curricula. The test cannot establish equivalence at this floor.

| Configuration | Public plain / negative | Full plain / negative | Both lifecycle / API | Caps | Format / syntax | Tokens | Generation s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Stock](COG-EXP-046-stock.json) | 18 / 18 | 2 / 3 | 1 / 0 | 0 | 0 / 0 | 7,992 | 1,053.34 | 10.45 |
| LoRA repeated | 2 / 3 | 0 / 0 | 0 / 0 | 20 | 20 / 0 | 23,905 | 3,567.13 | 11.01 |
| LoRA diverse | 8 / 11 | 0 / 0 | 0 / 0 | 6 | 6 / 0 | 11,954 | 1,918.79 | 11.00 |
| [Copied repeated](COG-EXP-048-copied-repeat.json) | 7 / 6 | 0 / 0 | 0 / 0 | 2 | 2 / 2 | 8,099 | 1,448.96 | 11.00 |
| [Copied diverse](COG-EXP-050-copied-wide.json) | 6 / 9 | 0 / 1 | 0 / 0 | 9 | 9 / 0 | 15,179 | 2,662.37 | 11.00 |

Each LoRA endpoint lost `ha-spool` to stock, gained none and tied on 23 issues. Neither shared an exact answer with stock. Repeated copied and repeated LoRA tied on all 24 issues with no identical answers.

On the first diverse public-only success, plain `ha-listeners`, diverse LoRA removed one-shot callbacks correctly but also removed persistent ones. Repeated LoRA returned no callback and spent much of its answer listing imports. Repetition generated almost twice the tokens at 6.70 versus 6.23 tokens/s. Truncation alone cannot explain the result: even the answers that passed the visible check were incomplete fixes. These are two curricula with different tasks and token exposure, not a controlled change in diversity alone.

## Diverse copied channels, attempt 1

The base model download ended 2,456,242,803 bytes short before inference. No answers were generated and no score was assigned. The T4 was released.

## Copied channels at step 256

Diverse versus repeated copied channels: 0 wins, 0 losses, 24 ties, exact two-sided p = 1, no identical answers. Neither method met the registered positive-signal criterion. Diverse copied lost `ha-spool` to stock and gained no paired issue (23 ties, no identical answers). Against diverse LoRA it tied on 24 with one identical answer. Diverse copied produced 5.70 tokens/s; 14 of its 15 public passes failed hidden checks.

The first diverse copied public-only success, negative `ha-savepoint`, rolled back the mapping after errors but deep-copied its values. Rollback replaced an object that callers expected to retain by identity. The one full success, negative `hb-headers`, normalized names, preserved duplicate values and rejected ambiguous request IDs. Stock missed that prompt. The improvement did not extend to the other wording.

### Exploratory regression check

All four trained models passed the visible expiry example on plain `hb-expiry` but failed the full suite. Repeated LoRA treated a zero deadline as missing; the other three attempted invalid arithmetic or key access on a record with null time-to-live. Stock passed. Among the 20 prompts where **all five** configurations ended before the cap, stock passed two full suites and the trained systems passed none. This subset was selected after generation; it shows that truncation is not the only failure mode, not how results would change with a longer budget.
