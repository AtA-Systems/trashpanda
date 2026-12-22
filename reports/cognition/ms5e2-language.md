# MS5E.2 · Seven sign errors block the frozen-language gate

**FAIL — stop before fitting.** English start 18002 lost one positive location and introduced a negative one in seven six-statement passages. Two questions that should have yielded **conflicting information** instead yielded a specific room. The other five start/language combinations passed. The [lock](../../docs/experiments/cognition-ms5e2-language.md) requires every combination to pass every check. No averaging, replacement, language repair or narrower panel.

[Proposal](../../docs/experiments/cognition-ms5e2.md) · [Symbolic preflight](ms5e2-symbolic.md) · [Raw predictions](ms5e2-language.json.gz) · [Counts](ms5e2-language.json) · [Offline checks](../../tests/test_replay_ms5e2_language.py)

## What the frozen components preserved

Each row uses the same retired fixtures. The passage column requires exact multiset equality, not just six occupied slots. Dispatch includes the decision and both arguments when needed. Bilingual answers require the right resulting meaning and both generated strings. Joint success additionally requires exact inputs and dispatch.

| Start | Input | Exact passages / 9,216 | Dispatch / 18,448 | Bilingual answers / 217,296 | Joint / 217,296 |
|---|---|---:|---:|---:|---:|
| 18001 | EN | 9,216 | 18,448 | 217,296 | 217,296 |
| 18001 | ES | 9,216 | 18,448 | 217,296 | 217,296 |
| 18002 | EN | **9,209** | 18,448 | **217,292** | **217,157** |
| 18002 | ES | 9,216 | 18,448 | 217,296 | 217,296 |
| 18003 | EN | 9,216 | 18,448 | 217,296 | 217,296 |
| 18003 | ES | 9,216 | 18,448 | 217,296 | 217,296 |

All six encoders preserved 16/16 queries, all six decoders rendered 10/10 supplied meanings. All versions had a probed terminal code. The reference required 10,256 calls per 18,448 inputs before store expansion. No suppressed, unnecessary or wrong-key requests appeared. This is **not learned routing**: the reference operates on saved predictions. Each decoder ran on the ten possible terminal codes, not on every crossing. The repeated store versions, languages and starts are not independent trials.

All failures came from B, the two-positive-room conflict contrast: 1,529/1,536 exact on English 18002. The same encoder preserved S 1,536/1,536, A 1,536/1,536, C 3,072/3,072 and D 1,536/1,536. The new unequal 1/2/3 assertion counts and the full C exclusion factorial therefore passed **on these fixtures**. They do not justify dropping B.

## What went wrong

The errors **preserved the count**. Every passage had six active slots. Seven positives disappeared and seven well-typed negatives not in the passage took their place. Six changed only polarity; the seventh changed room too. In that case the resulting same-room contradiction still gave the correct conflict answer. No duplicate or malformed extra was required to cause these errors.

| Passage index (zero-based) | Missing positive, all notebooks | Added negative | Effect on tested answers |
|---:|---|---|---|
| 797 | gray, garage | gray, garage | none |
| 893 | gray, kitchen | gray, kitchen | none |
| 941 | gray, bedroom | gray, bedroom | none |
| 1156 | purple, basement | purple, basement | attic instead of conflict |
| 1204 | purple, attic | purple, basement | conflict preserved by a different contradiction |
| 1228 | gray, attic | gray, attic | basement instead of conflict |
| 7901 | yellow, bedroom | yellow, bedroom | none |

For example, passage 1156 asserts that the purple notebook is in **both the attic and the basement**. English 18002 represented the basement assertion as a denial, leaving only the attic supported. Both the correct and corrupted graphs call for an immediate finish. A perfect call/no-call score cannot distinguish them. Both the empty and misleading store therefore gave the same wrong answer without access. The two affected questions account for four wrong version outcomes, not four independent questions.

Of 13 inputs using a corrupted grid, 11 preserved the decisions and both answers across every version. Of 139 version-level joint failures, **135 would be invisible to a check of dispatch and final answers alone**. Compare the [earlier singleton investigation](ms5e0b.md): here the error is a replacement at constant cardinality, not an extra active slot. A common mechanism has not been established.

### Post-hoc pattern, not a causal test

All seven missing assertions were **sentence five in the text**, positive notebook locations immediately following another positive statement about the same room. This is not an assertion about neural output slot five. Among B passages, each of six sentence positions had 192 positive notebook occurrences. The fifth lost 7/192; the other five positions lost none. Within the narrower fifth-position pattern, 7/72 failed and 65/72 did not. All seven already-saved reverse-order counterparts were exact. Reversal changes several positions at once. Item, color, neighboring signs, room order, template and position remain confounded. These are retrospective observations, not evidence for a causal position rule or a capacity limit.

## Custody and reproduction

22 December 2026 UTC. One 188.527 s local x86_64 CPU readout within 600 s, two Torch threads, Python 3.12.3, Torch 2.15.0+cpu, tokenizers 0.23.3. Deterministic 16 translations of retired E.0b keys, no sampling seed. Both word and token bags matched on the prespecified twins. Maximum passage lengths EN/ES 76/86 tokens; question lengths 9/11. All partner fingerprints matched. No learned cognitive calls, training, GPU, fresh split or repeat inference. Six separate cell logs agreed with the archive. All raw argmax fields including blank-slot contents and generated token IDs retained. No logits were collected.

- Freeze: `f7bfb98ae2a9cdaf0761a315ac84b7b31e13b479e30149fc65ed3834405a49f6`
- Raw gzip SHA-256: `713976736c639739d0431448418592eadecf04f24539887dda5974126e9475a6`

The [collector](../../scripts/ms5e2_language.py) pins the historical tokenizer, source hashes, input tensors and state fingerprints. The [offline reducer](../../scripts/ms5e2_language_report.py) reconstructs the schedule, canonical wires, reference decisions and bilingual results without checkpoints. Run from the repository root:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m scripts.ms5e2_language_report reports/cognition/ms5e2-language.json.gz reports/cognition/ms5e2-language.json
uv run --no-sync python -B -m pytest -q tests/test_ms5e2_language.py tests/test_replay_ms5e2_language.py
```

**Next decision:** review the failures before considering any new diagnostic. Preserve all three starts, the original gate and the counterexamples. Do not proceed to tool fitting or remove the multi-positive contrast.
