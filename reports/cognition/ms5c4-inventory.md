# MS5C.4 preflight · Can we get more identities without changing the frozen system?

**22 December 2026 · Inventory only.** No. We can write new names in English or Spanish, but the frozen interface has only **34 person identities**. There is ample room for new multi-person cases. The bottleneck is independent single-assertion comparisons under the [original group rule](../../docs/experiments/cognition-ms5c1.md#splits-and-downstream-reservation).

## What remains available

| People per comparison | Possible unordered groups | Excluded or reserved | Remaining |
|---:|---:|---:|---:|
| 2 | 561 | 539 | **22** |
| 3 | 5,984 | 2,124 | 3,860 |
| 4 | 46,376 | 8,338 | 38,038 |
| 5 | 278,256 | 8,945 | 269,311 |

Counts are complete people sets, not guarantees that every template or assignment is feasible. Reversing an assertion, changing the predicate, translating it or adding a paraphrase does not create another two-person group. Larger-group counts already exclude the 640 downstream reservations.

**What “unused” means.** All 22 are outside the 161 permitted training pairs. All 22 appeared in the earlier 18A bank on other tasks (8 roles, 6 part of speech, 5 combined, 3 sense). All 22 were also queried within larger MS5C comparison assignments. They remain unused as complete standalone groups under the specified MS5 rule, not as novel pairings across the project. None were sampled for a new test here.

The original direct-reversal family needs 32 single-assertion and 32 distractor groups **per split**. With checkpoints already locked, even one new confirmation split would be **10 short**. Two new splits would be **42 short**. Preserving 63/64 while replacing singles with distractors changes the test, not just the sample size.

## Why new spellings cannot fix it

1. **Text.** The pinned 768-token byte-level BPE reversibly encoded Alice, Bob, Carol, Lucía, Ximena and Avery under both input and answer preprocessing. This checks strings, not learned behavior.
2. **Meaning.** All six selected encoder heads and three selected equality reader heads output 118 classes. The 128-wide categorical table has 118 rows, not 128 usable concepts. The first out-of-range ID, 118, was erased in a synthetic event field and rejected in an answer. Ten spare vector coordinates are not ten trained identities.
3. **Names.** All 34 registered names round-tripped through both categorical wires. Each was used on both sides of practice facts and queries and as a named answer. The 161 unordered comparison query pairs exactly equal the pairs co-occurring in familiar practice. Prior [MS5C.0 checks](ms5c-preflight.md) confirmed that all six decoders could express the registered meanings. Their text vocabularies are not a new identity channel.

## Options for review, not authorization

- **Keep the frozen system:** design a separate, explicitly amended evaluation. For example, test all 22 singles separately and require every one to pass, alongside a fresh 64-group distractor test. A stricter observed rate on 22 does not restore the original sample size or establish equivalence. Preserve the singles until that decision is made.
- **Keep the original sampling requirement:** a new experimental lineage must reserve enough groups before training and evaluation. One additional supported identity would add at most 34 pairs; two would add 69. These are combinatorial upper bounds before training exclusions, not a plan for adding untrained labels. A broader vocabulary or dynamic binding would change the frozen pipeline and require separate validation.
- **Do not count aliases as new identities.** Substituting a known name and translating it back outside the model may be useful engineering, but it reuses existing internal pairs and tests an adapter.

No qualification decision, new panel, GPU allocation, learned forward pass or partner change. The [choice of C](../../docs/research/record/COG-J-051.md) stands.

## Reproduction

[Audit code](../../scripts/ms5c4_inventory.py) · [Counts and pins](ms5c4-inventory.json) · [Tests](../../tests/test_ms5c4_inventory.py). The audit verifies the MS5A manifest and tokenizer, loads hash-checked MS5B.2B language partners and selected MS5C.3 equality weights, inspects the original practice tensors and reconstructs historical group exclusions through C.3. It regenerates prior assignments for bookkeeping only, not to rescore them. It reports counts, not a list of remaining pairs.

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m pytest -q tests/test_ms5c4_inventory.py
# With retained artifacts: MS5A input, selected encoder directory, C.3 study root
uv run --no-sync python -B -m scripts.ms5c4_inventory INPUT ENCODERS STUDY reports/cognition/ms5c4-inventory.json
```

An existing result is compared, never overwritten. The public tests check bookkeeping and codec behavior without the private weights.
