# MS6 S2G · The name survives averaging, but wording still matters

Owner: [COG-EXP-020S2G](../../docs/research/record/COG-EXP-020S2G.md)

**Keeping question tokens helped on unfamiliar wording in both languages, but neither approach passed.** We asked a narrower question than [S2F](COG-EXP-020S2F-report.md): which of 32 standalone names occurs in a quantity or date question? No passage or value was available. Every target occurred literally and uniquely, so text matching would solve this constructed task. The receiver had only frozen vectors, no marked span or text.

## Same names, different wording

Each cell is the fraction ranked first among 32 names. Same held-out names and candidates under both wordings. Counts pool three seeds on the same 64 questions (32 names in two tasks), not 192 independent observations.

| Question representation | Familiar EN | New EN | Familiar ES | New ES |
| --- | ---: | ---: | ---: | ---: |
| Mean | 68.8% | 11.5% | 80.2% | 15.1% |
| Individual tokens | 74.5% | 22.4% | 77.6% | 34.4% |

On changed wording the token advantage was 10.9 points EN and 19.3 ES, with the same direction for every matched seed. Of 64 questions, top-ranked counts in seed order 11/23/47 were EN mean 8/9/5 versus token 16/15/12 and ES mean 7/10/12 versus token 26/22/18. On familiar wording the counts were EN 45/43/44 versus 42/47/54 and ES 50/53/51 versus 49/49/51. Every learned fit identified all 160 training questions among 80 names. The drop on the same test names after rewording is consistent with learning template-specific cues, not proof of a particular mechanism.

Even when restricted to the other name in the pair, changed-wording accuracy reached only 69.8% EN and 66.2% ES for learned means and 76.6% and 80.7% for tokens. Neither approach reached the [screening targets](../../docs/experiments/COG-EXP-020S2G-protocol.md) of 75% among 32 **and** 90% against the partner in each language. Uniform references are 3.125% and 50%.

## Controls and verification

Cells are **first-place count / partner wins / pairs where both win / mean reciprocal rank**. Direct rows use one pass (fit denominators 160, 160, 80; assessment 64, 64, 32). Learned rows sum counts across three fits (480, 480, 240 and 192, 192, 96). All use fit-only centering. Token rows take a maximum over question positions against the same pooled candidate as mean rows. “Both” also retains candidate tokens, averaging their best matches. This extra control changes two inputs, so it is not a clean measure of question pooling.

| Method | Fit | Familiar | New |
| --- | --- | --- | --- |
| EN Direct mean | 2 / 99 / 19 / 0.091 | 3 / 37 / 5 / 0.161 | 4 / 37 / 5 / 0.178 |
| EN Direct token | 5 / 107 / 30 / 0.111 | 6 / 38 / 6 / 0.211 | 6 / 33 / 2 / 0.191 |
| EN Direct both | 10 / 119 / 39 / 0.172 | 10 / 46 / 14 / 0.282 | 13 / 49 / 17 / 0.343 |
| EN Learned mean | 480 / 480 / 240 / 1.000 | 132 / 187 / 91 / 0.805 | 22 / 134 / 38 / 0.250 |
| EN Learned token | 480 / 480 / 240 / 1.000 | 143 / 187 / 91 / 0.839 | 43 / 147 / 51 / 0.379 |
| ES Direct mean | 11 / 106 / 26 / 0.143 | 8 / 35 / 3 / 0.229 | 5 / 36 / 5 / 0.191 |
| ES Direct token | 6 / 101 / 22 / 0.113 | 6 / 37 / 7 / 0.199 | 6 / 38 / 8 / 0.204 |
| ES Direct both | 7 / 109 / 29 / 0.134 | 9 / 37 / 5 / 0.247 | 9 / 43 / 11 / 0.248 |
| ES Learned mean | 480 / 480 / 240 / 1.000 | 154 / 183 / 87 / 0.864 | 29 / 127 / 31 / 0.284 |
| ES Learned token | 480 / 480 / 240 / 1.000 | 149 / 186 / 90 / 0.855 | 66 / 155 / 59 / 0.482 |

The untrained token-on-both-sides control matched the learned question-token arm closely on EN changed wording (13/64 versus 43/192); it was weaker on ES (9/64 versus 66/192). Keeping candidate tokens deserves attention, not a claim that attention or training is unnecessary.

A separate untrained check subtracted the two pooled question vectors and compared the direction to the difference between their name vectors. The intended pairing won on 68/80 fit, 25/32 familiar and 26/32 new comparisons EN; 77/80, 29/32 and 27/32 ES. This comparison uses **both questions together** and is unavailable for a lone question. It supports a recoverable name signal in pooled vectors when shared wording cancels. Each assessment reuses 16 name pairs over two tasks.

## Decision and limitations

Following pre- and post-score Antigravity review, do not move to a larger core or claim pooling erased the identity. The strongest consistent change was wording. A next diagnostic could test whether an offset common to one wording dominates the name signal, and which positions win token matching. Such a test must distinguish information from other test questions from what a single-query system can use. It has not been run.

Standalone names and contextual mentions differ; template tokens and punctuation may win maxima. A shared learned projection plus maximum similarity is one readout, not a bound on decodability. Candidate banks, synthetic names, repeated patterns and prior analysis of these examples limit transfer. This study does not demonstrate question-to-value binding, natural reading or interchangeability.

## Reproduction

Frozen at `22fa0f7`, 24 December 2026. Local x86-64 CPU, two threads, 41.50 seconds of 900 allowed, no GPU, interruption or recovery. Python 3.12.3, Torch 2.15.0+cpu, Transformers 5.27.0. Reused [S2E cache hashes](COG-EXP-020S2E.json) and [pinned mde inputs](COG-EXP-020S2D-inputs.json). S2F retained no token cache for familiar rewordings, so those 64 questions per language alone were re-encoded. Frozen mDeBERTa, no passage processing. Each of 12 diagnostic projections had 49,152 parameters and 60 full-batch updates. [Receipt](COG-EXP-020S2G.json) stores ranks, partner margins, difference cosines, training losses and environment, not weights. Run only the final line to summarize the published receipt without models. Exact cache hashes require the original serialized S2E inputs.

```sh
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.ms6_s2g --run "$S2E" "$MDE_DIR" "$NEW_JSON"
python -m scripts.ms6_s2g
```
