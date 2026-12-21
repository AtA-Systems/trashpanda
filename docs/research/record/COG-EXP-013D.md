# 13D · Can independently trained language interfaces preserve a frozen core’s capabilities?

**COG-EXP-013D · MS2 · Reported** · [Experiments](../experiments.md) · [Reproduce](../reproduce.md) · [Archived evidence](../../../historical/reports/cognition/d13/)

**Completed 2026-12-15 UTC. Yes on familiar wording, no on the alternate wording.** COG-MS-002 · COG-RQ-002, 003, 006 · [Journal 019](COG-J-019.md)

[M2 issue #97](https://github.com/AtA-Systems/trashpanda/issues/97) · [Frozen protocol](https://github.com/AtA-Systems/trashpanda-research/blob/79619a2e654c1f583ffd21843974a356fcb21bc4/docs/experiments/cognition-d13.md) · [Report and replay](https://github.com/AtA-Systems/trashpanda-research/blob/34f889048337d691efb065b554318e4ac76fcdd6/reports/cognition/d13/README.md) · [Discussion #96](https://github.com/AtA-Systems/trashpanda/discussions/96)

Three separately frozen [13B2](COG-EXP-013B2.md) systems each received independently trained English and Spanish encoders and decoders. No joint training. Paired accuracy requires **both questions on the same world** correct. Each cell below is the mean over three seeds, 256 new base worlds per task. Percent, familiar Template 0:

| Task | Structured → original | EN → EN | EN → ES | ES → EN | ES → ES |
|---|---:|---:|---:|---:|---:|
| Lookup | 100 | 100 | 100 | 100 | 100 |
| One hop | 100 | 100 | 100 | 100 | 100 |
| Two hops, early | 99.48 | 98.57 | 98.44 | 99.35 | 99.48 |
| Two hops, late | 99.48 | 97.79 | 97.66 | 99.35 | 99.48 |

**All primary conditions passed.** The largest paired loss was 1.82 percentage points (late EN → ES, descriptive 95% interval 0.82–2.82; limit 5). The largest cross-language penalty was 0.13 points (limit 2). All six decoders scored 16/16 on ideal answers. Fresh output form was 100% correct on Template 0. Frozen identities were unchanged. One individual seed lost 5.47 points on late EN → ES; the rule used seed means, not a guarantee for each fit. [Nine paths, interventions, seed spread and paired differences](https://github.com/AtA-Systems/trashpanda-research/blob/34f889048337d691efb065b554318e4ac76fcdd6/reports/cognition/d13/matrix.md).

**Secondary finding.** On those same worlds with Template 1, composed paired accuracy fell to **0–5.34%**. The rendering changes clause order and drops the initial task noun. No unknown tokens were involved. Spanish lookup still had perfect masks, but the original decoder answered both questions correctly only 2.08% of the time. [Input slot diagnostics](https://github.com/AtA-Systems/trashpanda-research/blob/34f889048337d691efb065b554318e4ac76fcdd6/reports/cognition/d13/masks.md) point to a wording-sensitive encoder, not just missing slots. This was not a gate.

**Decision:** propose [13E](COG-EXP-013E.md), independent replacement on controlled language. Do not infer open-ended language understanding, interchangeability or readiness to scale. No follow-up compute authorized.

**Subsequent scope decision ([Journal 021](COG-J-021.md)):** [Experiment 14](COG-EXP-014.md) includes single swaps in M2. The full [13E](COG-EXP-013E.md) robustness study moves to M3.

**Execution:** one T4, about 17 minutes of a separately approved four-hour ceiling, 12 fits, 36,000 updates, terminal test once, no repeats. All test bases were new even to historical training. Finite support means 497 of 512 one-hop edits appeared in historical training, never prior scoring. Reproduce the analysis from the [evidence](https://github.com/AtA-Systems/trashpanda-research/blob/34f889048337d691efb065b554318e4ac76fcdd6/reports/cognition/d13/README.md). The [original draft](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-013D/197b504341106f204ee3af3009545f2299240cb5) below predates approval; the frozen protocol above governs.

---

## Archived proposal (not current instructions)

**Revised proposal v2 · 2026-12-15 UTC · Not frozen, not run.** COG-MS-002 · COG-RQ-002, 003, 006 · [Initial proposal](COG-J-017.md) · [Revision rationale](COG-J-018.md) · [Discussion #96](https://github.com/AtA-Systems/trashpanda/discussions/96) · [Roadmap](Cognition-Roadmap.md)

**Decision:** advance to a replacement study (13E) before matched comparisons (14), or identify which language boundary needs repair. The test is controlled multilingual integration, not open-ended translation. A pass does not itself establish interchangeability.

## 1. Starting point and independence

[13B2](COG-EXP-013B2.md) missed its convergence rule. Its separately authorized fixed-budget test nevertheless established a useful structured control. Use the three **separate** checkpoints at 10,000 updates (13100–13102), a choice made after observing 13B2, not a claim of universal superiority. Verify the private bundles against the [published seals](https://github.com/AtA-Systems/trashpanda-research/blob/42fe325d0ca0e4483ebc9d18d190f55240ffe246/reports/cognition/query-roles-redo/10000/seals.json) with the [archived restore logic](https://github.com/AtA-Systems/trashpanda-research/blob/42fe325d0ca0e4483ebc9d18d190f55240ffe246/scripts/run_roles_redo.py). Do not rerun 13B2 or select a different seed.

Within each seed freeze the core, eight-step execution, Anchor, slot positions and masks contract, reference decoder and original tokenizer. Hash frozen weights and contract before and after. Train a fresh English encoder, Spanish encoder, English decoder and Spanish decoder independently per seed: **12 fits**. No joint optimization, partner updates, direct bilingual pairing, or core-answer gradients. Models share the frozen representation contract. Do not feed a parser, task label, gold mask, or gold answer to a learned path at inference.

## 2. Data and wording

Use lookup, one-hop graphs and both early/late two-hop branches. Each base world yields question A, changed query B, a relevant fact edit changing A’s answer, and an irrelevant edit preserving A’s answer. Match worlds across all nine paths and seeds. Exclude previously scored worlds; separate train, validation and test by canonical fact identity including edits and reorderings. Prefer disjoint EN/ES encoder training worlds with matched task distributions and equal budgets. Audit finite support before promising this or fixing counts. If infeasible, document the trade-off for review rather than silently relaxing isolation.

- **Primary integration:** train and validate with Template 0 only. Evaluate Template 0 on fresh held-out worlds.
- **Secondary generalization:** render those same test worlds with Template 1, changing clause order. Report the paired drop by task and input language. Never train, tune, select or gate on Template 1. Count structured paths once. Check both renderings for unknown tokens without fitting on held-out wording.

A paraphrase failure alone does not mean the latent contract failed.

## 3. Encoder objective

Use ordinary unshifted structured fields. Call the frozen [BankedAnchor](https://github.com/AtA-Systems/trashpanda-research/blob/42fe325d0ca0e4483ebc9d18d190f55240ffe246/scripts/role_core.py) **once** on those fields: fact positions `0..n−1`, query positions `16..16+n−1`. Do not apply the extra masked-row augmentation from 13B2 training: it covered a seventh position for three-hop tests, outside 13D.

```python
with torch.no_grad():
    target = frozen_banked_anchor.inputs(fields)
slots, logits = encoder(tokens)
loss = (alignment(slots, target) + F.binary_cross_entropy_with_logits(
    logits, target.valid.float(), reduction='none').mean(dim=1)).mean()
```

Use [alignment](https://github.com/AtA-Systems/trashpanda/blob/f90a4261c8c8f9723967ab5fec7432af5340a151/src/trashpanda/cognition/objectives.py) on valid target slots, plus unit-weight validity BCE over all 32 positions. **No `fields_loss` or `anchor.recover`.** The [default encoder objective](https://github.com/AtA-Systems/trashpanda/blob/f90a4261c8c8f9723967ab5fec7432af5340a151/src/trashpanda/cognition/training.py) compares against unbanked fields and the 13B2 `field_head` was never trained. Use predicted masks only at inference. Report alignment by bank, per-slot validity, exact whole-mask accuracy, missing and spurious slots, and any forced-valid fallback.

## 4. Decoder contract

Train only on detached `anchor.answers(gold)` and teacher-forced language-specific targets using next-token cross-entropy excluding padding. No core outputs during decoder fitting. Calibrate by greedy generation on all 16 gold answer identities, separately from performance on actual core answer slots.

| Gold symbol | English | Spanish |
|---|---|---|
| `e4` | The destination is e4. | El destino es e4. |
| `v3` | The value is v3. | El valor es v3. |

The [old renderer](https://github.com/AtA-Systems/trashpanda/blob/f90a4261c8c8f9723967ab5fec7432af5340a151/src/trashpanda/cognition/tasks.py) uses the same bare IDs in both languages. Define a new versioned grammar and fresh per-language tokenizers from the declared training grammar only. Keep the old decoder and tokenizer untouched. Distinct `e0..e7` and `v0..v7` determine the phrase from the answer alone because memory recall is excluded. Test punctuation, round trips, unknowns, input lengths and termination for every supported answer. Keep ≤6 whitespace words plus BOS/EOS; retain [TextDecoder.MAX_OUTPUT = 8](https://github.com/AtA-Systems/trashpanda/blob/f90a4261c8c8f9723967ab5fec7432af5340a151/src/trashpanda/cognition/language.py). Score semantic ID and language form separately. A bare symbol cannot earn language fidelity; reject ambiguous IDs and count exhaustion as failure.

## 5. Matched evaluation

| Input → output | Original symbolic decoder | Fresh English | Fresh Spanish |
|---|---|---|---|
| Structured | Core reference | Decoder on actual core slots | Decoder on actual core slots |
| English | Isolate EN encoder | EN → EN | EN → ES |
| Spanish | Isolate ES encoder | ES → EN | ES → ES |

The gold-slot calibration is **outside** this matrix. Structured → fresh tests whether a decoder trained on ideal slots tolerates the core’s actual output. Text → original isolates encoding. Failure confined to composed paths suggests a mismatch between interfaces.

For every cell and task report individual semantic accuracy, both A and B correct, A plus relevant edit correct, A plus irrelevant edit correct, `all_four` (all four correct on the same world), and exhaustion. Report requested-language fidelity on fresh decoder outputs only. Show paired differences by world, intervals and seed spread. Report `all_four` alongside paired accuracy; do not silently add it as a new gate after seeing results.

## 6. Proposed decision margins, not yet approved

- Structured → original: ≥97% paired per task. If weak, stop and investigate comparability before attributing failure to language.
- Gold Anchor calibration: 16/16 semantic answers per fresh decoder. Report actual structured → fresh results separately.
- Familiar-template integrated paths: ≤5 percentage points paired degradation against structured → original per task. For each input language, cross-language penalty ≤2 points versus its same-language output. Fresh output language fidelity ≥99%.
- Frozen identities unchanged. If the primary conditions pass, propose 13E. Otherwise use the isolated cells to decide whether encoding, decoding or composition needs repair. Defer scaling, depth transfer, adaptive recurrence, tools, memory and joint training unless a specific milestone decision requires them.

## 7. Proposed exit rule and resource ceiling

Fixed terminal budget, **not** a simultaneous convergence gate. Six encoders × 5,000 updates and six decoders × 1,000 (36,000 updates total); validate every 250 updates. Proposed ceiling: one T4 for two hours including setup, verified checkpoint transfers, scoring and shutdown. Confirm feasibility before freezing. No compute is authorized here, including a GPU pilot.

At full budget seal all components before scoring once. No best-step selection, per-fit extensions or alternate checkpoints. Loss and calibration curves diagnose optimization; continuing improvement is reported, not grounds to suppress the fixed-budget test. A calibration miss counts as a failure; retain downstream diagnostics. If time runs out early, preserve the last verified boundary and report incomplete, not a smaller-budget substitute. Abort on leakage, tokenizer contamination, numerical failure or frozen-weight drift. Recovery must preserve optimizer, stream, RNG, validation history and deadline. Any extension or repeat requires a separate decision.

## 8. Handoff for the next session

1. Read this proposal, [workflow](../contribute.md), [Discussion #96](https://github.com/AtA-Systems/trashpanda/discussions/96) and [13B2 evidence](https://github.com/AtA-Systems/trashpanda-research/blob/42fe325d0ca0e4483ebc9d18d190f55240ffe246/reports/cognition/query-roles-redo/README.md). Research baseline `42fe325d0ca0e4483ebc9d18d190f55240ffe246`; software `f90a4261c8c8f9723967ab5fec7432af5340a151`. Check for newer decisions or existing work before starting.
2. Obtain scope agreement and record the implementation issue against Milestone 2. Verify checkpoint availability, split capacity, exact targets, predicted masks, tokenizer coverage and deterministic replay without running the experiment. Stop if the three matching bundles are unavailable.
3. Before fitting, freeze the portable protocol in `AtA-Systems/trashpanda-research`: data and sample counts, seeds, optimizer and batch size, trainable inventories, fidelity/parser rules, denominators, per-seed versus aggregate pass rule, interval and multiplicity policy, calibration and failure handling, pilot isolation and actual budget. Document any changes from this draft.
4. Obtain separate compute approval. No training, test scoring or automatic launch follows from this proposal.
