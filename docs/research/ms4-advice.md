# MS4 review · What would another reader establish?

**Advisory record · 21 December 2026.** These three Antigravity responses preserve the proposal and its revisions, not an adopted protocol. [Decision 040](record/COG-J-040.md) accepts the existing bounded reader for progression. For the earlier education reviews see [language acquisition](language-reviews.md).

**Reading notes.** The library example illustrates a stated reason; it does not specify unrestricted explanatory QA. 17D has a restricted vocabulary and format, not a demonstrated detector for all negation. 18Z was not tested on independent notices. The first response's interpretation of [18E](../experiments/cognition-18.md) is advisory; its smaller panel and uncertainty rules are changes, not equivalent evidence. Both-decoder correctness is a paired measure by input language, distinct from the four individual route scores. Joint training was rejected. A lookup tie would limit the claim of added reasoning value, not invalidate modular composition. Missing passage evidence is not the same as inability to process an input.

**Editorial note (not part of the preserved advisory).** In [18Z](../../reports/cognition/18z.md), **37.76%** is the W reader's selected-checkpoint score for exact passage facts on both members of each unfamiliar-wording/held-relationship pair. **58.75%** is the separate selected-checkpoint rate where both answer languages were correct on both members of those pairs. Neither is a human-prose score or a new gate.

## Initial qualification proposal

```text
### Verdict: Bounded QA Cannot Close Original MS4
Natural inventory/handoff object-location QA **cannot close original MS4**. Original MS4 requires ordinary EN/ES passages and open explanatory questions (e.g., library repairs: “Why…?” / “Who…?”) without templates. Limiting MS4 to object-location notes turns it into a single-schema benchmark and silently weakens the milestone.

Bounded natural-prose notes *can* resolve open question **17E** (currently a 24/24 template smoke check). Yet **17D** rejects negation and format variants, and **18Z** reaches only 37.76% exact paired facts synthetically (58.75% unfamiliar pairs). Neither handles ordinary prose; spending a 32-writer panel now wastes budget on predictable failure.

### One Minimal Credible Experiment (Lean MS4 Gate)
Run one sealed test against **original MS4** only once a candidate parses free-form prose:

- **Sample Units:** 40 fresh, non-translated everyday 2–5 sentence situations (20 EN, 20 ES: notices, schedules, handoffs—matching MS4’s library example), disjoint from dev, 17E, and spent panels. Each situation yields 4 items: original supported, relevant edit (answer changes), irrelevant edit (answer unchanged), and unsupported (must abstain). Score all 4 routes (EN/ES inputs × EN/ES decoders) across every trained start (160 items × 2 decoders × starts).
- **Staffing (Feasibility Stress-Test):** With zero writers committed, 18E’s 32 writers + 2 judges is stalled. Minimum credible staffing: **8 fresh paid native writers** (2 disjoint pairs/language) + **2 independent bilingual judges** (~20–25 total hours). Within each pair, each writer drafts 5 passages/edits; their partner writes questions/answers blind to the model—preserving independent phrasing at ¼ headcount.
- **Controls:** No templates, examples, or model feedback. Verify one frozen core pass feeds both decoders without recomputation or weight changes. Judges must hit Cohen’s κ ≥ 0.80 on a disjoint balanced calibration set before blind grading. Keep **all** eligible items (including grammar rejections) in the primary denominator, plus an all-submitted denominator counting exclusions as failures.

### Gate, Uncertainty & Stop Decisions
- **Operational Gate** (averaged equally across situations, pairs, starts, routes): ≥85% overall meaning; ≥80% per route; ≥90% paired edit sensitivity (changed on relevant, unchanged on irrelevant); ≥90% unsupported abstention per route (tracking false refusals separately); ≥95% cross-decoder agreement (reporting both-correct).
- **Uncertainty:** 20 situations/language yields ~±12–16 pp 95% bootstrap CIs, and 2 pairs/language is too few for team resampling—report per-pair scores alongside situation-clustered CIs. This cleanly **falsifies** weak models but cannot certify borderline passes.
- **Stop/Failure Rules** (run once; burn panel after scoring):
  - **Fail:** Any upper 95% CI < threshold, any route <75%, or decoder-switch violation → reject MS4.
  - **Pass:** All point estimates clear thresholds, lower 95% CIs exceed 70% per route (80% abstention/agreement), no pair/start collapses → close MS4.
  - **Hold:** Point estimates pass but CIs miss floor → hold MS4 open for a fresh larger panel.
  - **Staffing Stop:** Without 8 fresh writers + 2 calibrated judges, keep MS4 and 17E **open**; never substitute synthetic or spent panels.

### Comparison to 18E & Flagged Amendments
- **Unchanged from 18E:** Same thresholds, edit/abstention controls, blind κ ≥ 0.80 judging, zero-recompute switch, and rejection-inclusive denominators.
- **Flagged Precision Amendment:** Cuts 18E from 32 writers / 160 situations to 8 / 40, dropping team bootstrapping for feasibility, offset by lower-CI pass floors.
- **Flagged Scope Amendment:** Because broad language is deferred, natural inventory/handoff QA can only close **17E** or a formally renamed **MS4-Bounded** amendment—never original MS4.
```

## Follow-up on a notices reader

```text
**Frank Verdict**
Frozen **17D** and **18Z** are insufficient: 17D rejects free-prose negation and phrasing shifts, while 18Z (37.76% synthetic exactness) cannot handle unscripted notices or “why” reasons. A credible candidate for bilingual schedule/location notices (who, when, where, why, unsupported) in free prose is testable without solving language acquisition **only** as bounded notice comprehension—not open MS4—and scratch encoders still risk severe out-of-vocabulary failure.

**Pretrained Components & Output Labels**
- **Pretrained encoders** test a **different claim** (language-neutral reasoning over pretrained semantics, not language acquisition). Only *separate* frozen monolingual EN and ES encoders preserve input separation—no shared multilingual encoder, translation, or LLM.
- **Controlled output labels** (bilingual sets for roles, places, times, ~15 stated-reason classes, `unknown`) fit a **demonstration** or bounded milestone amendment, **not** open-explanation MS4 qualification.

**Minimal Build-and-Falsify Experiment**
- **Representation:** Separate EN and ES encoders map notice and question prose into `K×d` continuous latents. A text-free **core** computes one frozen state `h` from latents alone (no raw text, language IDs, or gold tags). Separate EN and ES decoders read frozen `h` without recomputation to output language-specific labels.
- **Training:** End-to-end answer loss on diverse domain notices (paraphrases, negation, edits, unanswerables) without new general pretraining, plus contrastive edit loss (pull irrelevant edits together, push relevant edits apart) and a language-adversarial penalty on `h`. Ablate scratch vs. separate frozen monolingual encoders.

**Cheap Dev Go/No-Go & Collapse Guards**
Before any human panel, test on 50 held-out unscripted internal notices (25 EN, 25 ES × original, relevant edit, irrelevant edit, unsupported).
- **Guards:** Reject raw agreement. Require **both-correct cross-decoder accuracy** (blocks shared mistakes), **answerable recall** alongside **abstention** (blocks “always unknown”), and **paired edit accuracy** (accurate change on relevant edit; invariance on irrelevant edit).
- **Gate:** Go only if all 4 routes hit ≥75% both-correct, ≥80% paired edits, ≥85% abstention, and ≤10% false refusal; else falsify and stop.

**Demo vs. Qualification & Cost**
Clearing dev is a **demonstration**; **qualification** requires a sealed, blind, fresh human panel. **No cost is authorized.**
```

## Revision after requiring independent training

```text
**Critique**
Fair correction: end-to-end training breaks independent module training, and 18Z was untested on independent notices. Your frozen-interface route preserves modularity without foundation models, and deterministic lookup is the right diagnostic.

**Biggest Failure Mode**
**Scratch-reader collapse plus a redundant core.** Pushing paraphrase, negation scope, and unseen wording onto small domain-only readers causes OOV and slot misparses before the core runs; frozen composition cannot recover. Worse, if the core only learns single-row `select/project/missing`, deterministic lookup will match or beat it, showing the neural core adds noise, not reasoning.

**Smallest Credible Route?**
Nearly. **Cut `stated reason` from the first gate** (or isolate it): reasons have the highest lexical variance and fail first under scratch training. Keep polarity/cancellation updates so the core exceeds trivial lookup, and keep `unknown` separate from `unsupported`.

**Blocking Label Matching & Rubric Hiding**
- **Unprimed prose:** Authors write notices from scenarios without seeing schemas or vocabularies, forcing paraphrases and negated decoys ("moved from B to C").
- **Honest claim ceiling:** Closed answer codes prove bounded notice reading, not open comprehension; grade decoded phrases with blind humans, not just code overlap.
- **No aggregate hiding:** Report per-field scores, the `answerable`/`unknown`/`unsupported` confusion matrix, **paired edit accuracy** (original, relevant, and irrelevant edits all right), **cross-decoder both-correct** from one core call, and the **core-vs-lookup delta**.

**Realistic Go/No-Go (Dev Before Human Eval)**
- **Go:** All 4 routes hit ≥75% both-correct on answerable notices, ≥80% paired edits, ≥80% `unknown` recall, ≤15% false `unsupported`/refusal, and core within ≤3 points of lookup.
- **No-Go:** Miss any gate, or >25% of natural notices fall into `unsupported`—stop and falsify scratch domain readers. No scope expansion or authorization.
```
