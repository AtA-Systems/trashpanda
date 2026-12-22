# Research publication contract

Trashpanda research studies performant modular architecture: components that can be trained, swapped and run independently under bounded resources. Public research pages contain provisional experiment records only; there are no reviewed or published findings.

This page defines names, ownership and workflow. The offline checker enforces the parts that can be checked without network access.

## Canonical owners

Keep each fact in one owner page. The catalogue and journal are generated views, not additional indexes to maintain.

| Fact | Owner |
| --- | --- |
| Overview | [`docs/start-here.md`](../start-here.md) |
| Current progression | [`docs/research/roadmap.md`](roadmap.md) |
| Milestone | [`docs/research/milestones/msNN.md`](milestones/ms01.md); MS1–MS5 are required, and later contiguous pages are allowed |
| Study | [`docs/research/record/COG-EXP-###<SUFFIX>.md`](record/COG-EXP-019B2B.md) |
| Journal entry | [`docs/research/record/COG-J-###.md`](record/COG-J-046.md) |
| Research question | [`docs/research/record/Cognition-Questions.md`](record/Cognition-Questions.md) |
| Limits and negative results | [`docs/research/findings.md`](findings.md) |
| Generated catalogue and journal | [`experiments.md`](experiments.md), [`journal.md`](journal.md) |
| Verification and help | [`reproduce.md`](reproduce.md), [`contribute.md`](contribute.md) |

The roadmap is the source for current progression. Each `msNN.md` page has the exact H2 sequence `Question`, `Test`, `Observations`, `Limits`, `Decision`, `Evidence`, starts with matching `MSn`, and is linked from the roadmap. There must be no gaps after the required MS1–MS5 baseline.

## IDs and new resource names

Use uppercase IDs exactly as shown:

- `COG-EXP-###` with an optional uppercase alphanumeric suffix, such as `COG-EXP-020A`.
- `COG-J-###` for dated journal entries.
- `COG-RQ-###` for rows in the single question register.
- `MS1`, `MS2`, and so on, with zero-padded filenames such as `ms01.md`.

New resources are tied to their study ID and role. Do not create parallel `docs/research/protocols/`, `docs/research/reports/` or `docs/research/corrections/` directories.

| Resource | Required filename |
| --- | --- |
| Protocol | `docs/experiments/COG-EXP-020A-protocol.md` |
| Report | `reports/cognition/COG-EXP-020A-report.md` |
| Evidence index | `docs/research/evidence/COG-EXP-020A-evidence.md` |
| Correction or amendment | `docs/research/evidence/COG-EXP-020A-evidence-amendment-01.md` or `docs/research/evidence/COG-EXP-020A-evidence-correction-01.md` |

`COG-EXP-020A` and its paths in this table are fictional examples, not live pages. A live ID/link example is [COG-EXP-019B2B](record/COG-EXP-019B2B.md); a live journal example is [COG-J-046](record/COG-J-046.md). Do not link to the fictional 020A pages as if they existed.

The checker has a compact, frozen inventory for known legacy files in these paths. Legacy names remain readable and are not templates for new pages. New pages need an `Owner:` line naming the same existing study ID as the filename. A correction or amendment also needs `Corrects:` or `Amends:` for that owner. Do not use temporary Git hashes as identity.

## Page shapes

Milestones use this shape:

```markdown
# MS6 · Short name

## Question
What architectural question is this milestone meant to answer?

## Test
What comparison, controls, held-out material and resource boundary would answer it?

## Observations
What provisional records or failed checks exist?

## Limits
What remains untested or out of scope?

## Decision
What may proceed, what is deferred, and what is not authorized here?

## Evidence
Link the owning records and evidence pages.
```

A study begins with an H1 question and one metadata line. The 020A sample below is intentionally unlinked because that ID is fictional:

```markdown
# Can the core be replaced without joint retraining?

**COG-EXP-020A · MS6 · Proposed**

Question, scope and alternative explanation.

Protocol: `docs/experiments/COG-EXP-020A-protocol.md`
Evidence: none yet
Journal: `COG-J-047` (link it after the journal file exists)
```

`Proposed`, `Planned`, `Running`, `Deferred` and `Open` records may have no evidence link. Other statuses require an existing local evidence or frozen historical-evidence link. Status is workflow state; it does not turn an observation into a finding.

Use these exact linked `Owner:` lines when the owner is the existing `COG-EXP-019B2B` study:

```markdown
# docs/experiments/COG-EXP-019B2B-protocol.md
Owner: [COG-EXP-019B2B](../research/record/COG-EXP-019B2B.md)

# reports/cognition/COG-EXP-019B2B-report.md
Owner: [COG-EXP-019B2B](../../docs/research/record/COG-EXP-019B2B.md)

# docs/research/evidence/COG-EXP-019B2B-evidence.md
Owner: [COG-EXP-019B2B](../record/COG-EXP-019B2B.md)
```

For evidence changes, use only these names and matching links:

```markdown
# docs/research/evidence/COG-EXP-019B2B-evidence-amendment-01.md
Owner: [COG-EXP-019B2B](../record/COG-EXP-019B2B.md)
Amends: [COG-EXP-019B2B](../record/COG-EXP-019B2B.md)

# docs/research/evidence/COG-EXP-019B2B-evidence-correction-01.md
Owner: [COG-EXP-019B2B](../record/COG-EXP-019B2B.md)
Corrects: [COG-EXP-019B2B](../record/COG-EXP-019B2B.md)
```

Do not repeat the same material in every file: the protocol owns design, data rights, budgets, controls and stopping rules; the report owns observed metrics and runtime; the evidence index owns replay and receipts; the journal owns the decision; the study links these resources and states interpretation; the milestone summarizes.

A journal file can start with this paste-ready header:

```markdown
# Journal 047 · Short decision title

[COG-J-047 · Journal](../journal.md) · YYYY-MM-DD · COG-RQ-###

**Decision:** State the dated decision and its limits.
```

## Workflow

1. Choose an existing question or add a `COG-RQ-###` row and select the relevant `MSn` page. Discuss alternatives before work is agreed.
2. Assign one study owner and create the `Proposed` study record. Freeze the protocol and resource boundary before looking at held-out results; a proposal does not authorize compute.
3. Run only the agreed scope. Record negative or inconclusive results, uncertainty, cost, limits and reproduction boundaries.
4. Link the study to its report, evidence index and dated journal decision. Link existing diagnostics; do not mint a second study ID for a diagnostic.
5. When the agreed work and replay are complete, update the study metadata explicitly from `Proposed` to `Complete`. Completion records the experiment state; it is not a reviewed or published finding.
6. Run `uv run --no-project python scripts/check_publication.py --write`, inspect the generated pages, then run `uv run --no-project python scripts/check_publication.py` and `uv run --no-project --with pytest python -m pytest -q -m unit tests/test_publication.py`.
7. For a correction, preserve the original page and add the linked evidence correction or amendment plus a dated journal follow-up. Do not alter frozen protocols, manifests, historical evidence or active output paths.

The checker validates names, links, ownership and stored receipts. It does not review a result or certify a model.
