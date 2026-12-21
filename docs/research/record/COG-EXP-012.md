# 12 — What changes when the same problem arrives as text?

**COG-EXP-012 · MS2 · Reported** · [Experiments](../experiments.md) · [Reproduce](../reproduce.md) · [Archived evidence](../../../historical/reports/cognition/interface-fidelity/)

[Catalogue](../experiments.md) · [Design decision](COG-J-009.md) · [Interpretation](COG-J-010.md) · [Issue #81](https://github.com/AtA-Systems/trashpanda/issues/81) · [Evidence and replay](https://github.com/AtA-Systems/trashpanda-research/tree/36f40ade2e3cce645018f0ee6a1bffb4763fd5b3/reports/cognition/interface-fidelity)

**The learned input path lost substantial accuracy even with the core and decoder held fixed.** In graph questions at familiar depths, changing only the wording dropped English accuracy from 89.84% to 24.35%. At longer depths, even familiar wording was insufficient. Fixing slot validity alone recovered little. Variables also exposed weaknesses downstream of the text encoder.

## Design and primary result

We restored the original three M1 checkpoints without fitting or model selection. Each checkpoint saw the same 384 validation and 3,072 test worlds, all distinct from every original split. We crossed depths 2–7 with two controlled wordings in English and Spanish, balanced answers and variable operations, and held the eight recurrent steps fixed. No tools, memory or adaptive stopping. The structured path receives explicit roles, ordering and validity, not the executed answer. This tests the **whole input path**, not a pure measure of information content.

The primary difference is learned English minus structured input using the same English decoder. Scores are percentages; differences and 95% intervals are percentage points. Each test task has 1,536 independent world groups; repeated templates and seeds were averaged within worlds. Intervals describe world variation conditional on these three models, not uncertainty over retraining. The ±5 pp margin was for deciding what to investigate, not a product standard.

| Test task | Structured | English | Difference [95% interval] | Differences by seed 0 / 1 / 2 |
|---|---:|---:|---:|---:|
| Graph | 90.99 | 33.27 | −57.73 [−59.06, −56.39] | −60.94 / −58.79 / −53.45 |
| Variables | 65.02 | 52.05 | −12.97 [−14.40, −11.54] | −12.60 / −14.03 / −12.27 |

Both intervals fall wholly below −5 pp. Differences were calculated before rounding. The earlier M1 aggregate included memory and a different task distribution; its 17.5 pp gap is not directly comparable.

| Operation | Validation structured / English | Test structured / English | Test Spanish input → English |
|---|---:|---:|---:|
| Follow graph | 90.28 / 32.90 | 90.99 / 33.27 | 35.88 |
| Last write to target: set | 67.36 / 44.79 | 62.20 / 45.01 | 44.62 |
| Last write to target: copy | 64.58 / 60.94 | 67.84 / 59.09 | 53.23 |

## Separating wording from depth

The held-out wording was absent from training, not from prior M1 testing. The paired gap changed by −29.60 pp [−32.04, −27.16] on graphs and −12.26 pp [−14.13, −10.39] on variables when switching from familiar to held-out wording. Secondary intervals are descriptive, not multiplicity-adjusted. The averages hide an important exception:

| Test questions | Structured | English familiar | English held-out | Spanish familiar | Spanish held-out |
|---|---:|---:|---:|---:|---:|
| Graph, depths 2–4 | 99.78 | 89.84 | 24.35 | 89.71 | 30.08 |
| Graph, depths 5–7 | 82.20 | 6.29 | 12.59 | 5.82 | 17.93 |
| Variables, depths 2–4 | 78.30 | 74.78 | 61.15 | 72.83 | 54.21 |
| Variables, depths 5–7 | 51.74 | 41.58 | 30.69 | 38.76 | 29.90 |

English output throughout. Depths 2–4 were trained, 5–7 were not. On longer graphs the ordering **reverses**: both English wordings perform poorly, with familiar wording worse. Length and number of fields also grow with depth. This does not isolate an algorithmic reasoning limit. A graph here is a single chain: identifying the only destination that never appears as a source could solve it without following labels. Variable depth counts instructions, not necessary causal steps.

## What the controls establish

- **Masks:** at least one predicted English validity bit differed in 61.09% of graph and 60.34% of variable presentations. Replacing just the mask on the pre-mask vectors changed graph accuracy from 33.27% to 33.79% (262 corrections, 214 regressions) and variables from 52.05% to 52.09% (243 corrections, 239 regressions). The small net gain does not mean masks never matter. It does rule out mask replacement alone as a sufficient remedy here.
- **Decoder:** both decoders achieved 100% on projected reference answers. Using Spanish output instead of English gave 90.97% structured vs 33.05% English-input graph accuracy, and 64.93% vs 52.06% on variables. Raw and semantic accuracy agreed, with no decoding exhaustion. Answers are shared identifiers, not a test of fluent translation. Decoding ideal slots does not guarantee decoding noisy core outputs.
- **Input dependence:** unmatched English input within the same test stratum scored 12.99% on graphs and 11.53% on variables; pooled English input bypassing the core scored 4.76% and 4.80%. Uniform guessing among eight balanced target values is 12.5%. These are specific controls, not a proof of how the core reasons.
- **Downstream limits:** structured variable accuracy fell from 91.67% at two instructions to 47.14% at seven. Better text encoding alone cannot be assumed to resolve that failure.

## Reproduction and costs

[Execution v1](https://github.com/AtA-Systems/trashpanda-research/blob/3e212f49d6a514da051e37ce8cadb2394bd58331/docs/experiments/cognition-interface-execution.md) · [Validation](https://github.com/AtA-Systems/trashpanda-research/blob/36f40ade2e3cce645018f0ee6a1bffb4763fd5b3/reports/cognition/interface-fidelity/validation-summary.json) · [Test cells](https://github.com/AtA-Systems/trashpanda-research/blob/36f40ade2e3cce645018f0ee6a1bffb4763fd5b3/reports/cognition/interface-fidelity/test-summary.json) · [Accounting](https://github.com/AtA-Systems/trashpanda-research/blob/36f40ade2e3cce645018f0ee6a1bffb4763fd5b3/reports/cognition/interface-fidelity/execution.json)

One T4, 650 seconds from allocation request to release, no training. Displayed balance decreased 0.16 units; elapsed time at the advertised rate implies 0.238 units, not a final bill. All three validation passes preceded scoring the test split. The eight output digests, unchanged model hashes and both summaries were checked. Public predictions support offline replay; repeating inference requires private checkpoints.
