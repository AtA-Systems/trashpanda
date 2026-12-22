# MS5C.1 · Can a new core read direct evidence behind frozen language components?

**Revised design for review · not a training authorization.** [Boundary result](../../reports/cognition/ms5c-preflight.md) · [Language pins](../research/record/COG-J-046.md) · [Reproducible inventory](../../reports/cognition/ms5c1-plan.json). The installed system failed both supported answers and abstentions. Establish a reading reference, not a causal diagnosis of the old core or a learned transitive operation.

## Intervention and education

Fit one fresh 18B categorical `Core` per original initialization (18001–18003). Only the clean categorical event wire and answer codes enter training. Use `sequence_loss` over five answer positions. No raw language, task identifiers, transitive labels, auxiliary losses, gradients into a partner, or rule at inference. Compare with the original core behind the same six selected encoders and original decoders. Keep `System.read`: one core call, two outputs.

The [practice generator](../../scripts/ms5c1_practice.py) and [batch builder](../../scripts/ms5c1_plan.py) use repository synthetic materials only. Seed 19011, 5,000 shuffled batches of 24 repeated in the same order for ten passes. Every batch retains the 14 non-comparisons from the corresponding 18B grounded-v2 step. The ten comparisons comprise:

- Four supported: single assertion, independent distractors, overlapping participants, and a contradiction concerning another pair.
- Three missing: chain, fork, mixed dimension. Half the mixed cases assert the queried pair only in the wrong dimension.
- Two contradictions about the queried pair and one consistent repetition. Include same-predicate and inverse formulations. Only `s18b_data.resolve` supplies the labels; chains never license unstated conclusions.

Per pass: 70,000 familiar rows plus 25,000 named, 15,000 missing and 10,000 conflicting comparisons. Each query predicate occurs 12,500 times, each named answer position 12,500 times. All three answer classes include two-, three- and four-record passages. Fact order is randomized, not quota-balanced. The inventory records counts, histograms and ordered clean-record/answer digest. This is a data audit, not an inference result.

## Splits and downstream reservation

Keep the two [MS5C.0 splits](cognition-ms5c.md) intact and append three new control families per split (seed 19012). Validate their original hashes before extending. Both splits contain nine comparison families × 64 paired assignments and seven retention families × 128 individual items. Both members of a comparison must succeed together. Disjointness is by complete unordered comparison people group, not individual assertion, name, text fragment or arbitrary subgraph. All asserted and queried training edges must be 18B training-safe. No prior MS5 comparison evaluation group, language probe group, reader holdout or future swap reservation may enter comparison practice. The original C **education** groups can recur. The seven familiar tasks explicitly measure retention; identical unordered facts plus query recur in practice, with per-split counts in the inventory. No claim of unseen-task transfer.

Only the 40 original C training pairs are used for two-person practice. The last 22 unused two-person groups are not training-safe. Reader direct reversal uses 32 single-assertion and 32 distractor pairs per split. For the subsequent swap, `reserve()` separately commits **640 fresh groups** (seed 19013): 64 per family per validation/confirmation split, direct reversal with fixed distractor (`AC BD` vs `CA BD`, four people), independent edit (four), edge and mixed (three each), reconnect (five). No two-person group is needed there. The reservation pins group lists only; later work must use those lists before generating training or scoring inputs. No future swap labels or scores here.

## Shortcut controls and gates

Schematic `>` means older or heavier. Queries ask for the winner of the indicated pair. Balance answer side and inverse wording. An unchanged passage paired with a different question must produce a different answer. Each row below is a separate gate, not pooled with easy cases.

| Family | Matched intervention | Direct answers | Shortcut challenged |
|---|---|---|---|
| Original conflict | `A>C, A<C` vs `A>C, C<A`, fixed distractor | conflict vs A | Ignoring inverse predicates |
| Repeat | `A>C, C>A` vs `A>C, A>C`, fixed distractor | conflict vs A | Repeated ordered arguments imply contradiction; same cue now predicts the opposite |
| Scope | Same facts `A>C, B>D, D>B`, ask BD then AC; half also repeat `A>C` | conflict vs A | Any conflict anywhere; answering by occurrence count |
| Dimension | Same facts A older than C, B heavier than D; ask heavier then older about AC | missing vs A | Endpoint match without checking the dimension |

Each family contains 64 pairs. Scope also requires **≥26/32 separately** with and without equal endpoint frequencies. A pass on these finite templates does not exclude all shortcuts. MS5C.0 did not test every new construction. Preserve a failed composition even when supplied fields work; report exact input fields, predicted-field lookup and supplied-answer decoding separately. Do not relax duplicate support or discard hard cases.

**Per start**, require ≥52/64 on each comparison family (≥63/64 direct, report both direct strata) on (i) supplied-field answer codes, (ii) predicted-field answer codes per input language, (iii) both required generated answers together per input language. Apply the scope strata floors at each level. Report EN→EN, EN→ES, ES→EN, ES→ES separately too. Exact codes are canonical through EOS; invalid generations fail. On every familiar family require ≤6 net losses per 128 versus the original core behind the same language partners, separately for supplied codes, predicted codes, EN, ES and both outputs per applicable route. Report paired breaks/fixes, supported false refusals, conflict errors, unsupported assertions and rejections. Give descriptive 95% Wilson intervals per family, start and route using independent assignments, not repeated languages as independent samples.

**Controls, not alternative routes:** (1) deterministic direct lookup on predicted fields is a diagnostic ceiling for that rule, never a learned score; (2) query-only erases all seven fact records before packing, retaining just the query for the selected core; (3) blank-core bypasses the core with all-zero invalid answer IDs and preserves the existing invalid-answer mask. Verify blank outputs are rejected, not rescued by decoder priors. Query-only must fail direct reversal on supplied fields (zero complete pairs because queries are identical); neither ablation may pass the overall comparison gates. Score these separately from normal inference. Verify partner hashes before/after and reinstall the original core for exact output replay.

## Selection is not convergence

Fixed AdamW, LR 0.0006, weight decay 0.01, norm cap 1, deterministic FP32. Save all 50 checkpoints at 1k intervals through 50k, without stopping or changing LR on validation. Per start select from 5k onward using highest equal-family macro exact supplied-field answer-code score across all 16 families, then lowest mean family answer loss, then earliest step. Record ties. Lock selected pins before a single confirmation readout. Compare original, 5k, 50k and selected at all three levels. Only selected can qualify; never mix policies across starts.

[Monitor](../../scripts/ms5c1_monitor.py) patience is **descriptive only**. Initialize the trailing three-check mean at 5k, reset only on ≥0.5 percentage point improvement over reference, report first 15 stale checks, later resets and terminal stale count. Stagnation can include collapse. Report separately the 41k–50k ranges (stable only if macro range ≤1 point and family ranges ≤3 pairs or ≤6 familiar rows). For **both 5k–50k and 40k–50k inclusive** record the largest single-family adjacent decline and peak-to-later-trough decline, family, magnitude and both steps. A 39k→40k cliff appears in the full window even if the last ten checks are flat. Retain the full trace including 1k–4k. None of these summaries proves convergence, chooses a model, or overrides confirmation.

## Before any allocation

Run from the project root, CPU only, no weights required:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m pytest -q tests/test_ms5c1*.py
uv run --no-sync python -B -m scripts.ms5c1_plan reports/cognition/ms5c1-plan.json
```

Requested cap: one T4, 60 minutes including transfers, three starts, 50k steps each. Local two-thread CPU confirmation after verified publication and release, cap ten minutes. Before allocating require explicit authorization, final source/protocol pins, input and stream verification, synthetic training and checkpoint round-trip tests, no partner gradients, gate and ablation tests, successful controller storage probe and a release guard. Stop on corruption, nonfinite state, deadline or transfer failure. No automatic retries or partial pass. Preserve every attempt and all snapshots. A full pass warrants only a separate swap proposal. No reasoning training.
