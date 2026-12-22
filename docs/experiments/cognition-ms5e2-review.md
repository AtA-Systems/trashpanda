# MS5E.2 · Why the evidence tests changed

[Revised design](cognition-ms5e2.md) · [E.1 retrospective](../../reports/cognition/ms5e1-review.md) · [Capacity witness](../../scripts/ms5_role_capacity.py)

This is a design discussion, not model evidence. The first proposal (SHA-256 `b314db6c492c5da28ed16f677a4e3983ca90476e53886dc14170d505ef1fa688`) was challenged after local E.1 commit `b2f22bd`. Antigravity reviewed supplied material and contributed candidate contrasts; it did not inspect the workspace or independently execute the study. No E.2 data, fitted model, confirmation result or E.3 reservation exists.

## What failed on paper

The first proposal used only two assertions per mentioned item. Every local finish had one negative, while every call had zero or two. A policy that never read positive evidence could therefore choose every first action correctly. Also, every mentioned lookup target excluded *both* passage rooms. After checking the returned key, a policy could report conflict whenever the query and returned room appeared somewhere in the passage, without binding them together.

Our abstract check crossed 8×7×6×5 ordered distinct room quadruples, two support directions, three call contexts (negative-only, absent, bare), four key outcomes (match, either one-field mismatch, miss) and four room values. The shortcut agreed on all **161,280** combinations. The room on a miss is a redundant loop index. This is a truth-table identity, not a sample size or a model score.

## How the collaboration changed the design

1. We proposed varying per-key counts within six records and moving a query exclusion while keeping the passage bag fixed. Antigravity supplied A (1/2/3 facts with a polarity swap) and B (two distinct positives versus two negatives). We retained both. A has three mentions of each room, not four and two. A single assertion **within a six-statement passage** is not the failed singleton-passage task.
2. Our first binding pair used a third local room. Antigravity pointed out the extra language and room-capacity assumptions. Instead, C keeps two local rooms. Hold the query X, returned room P and all local facts except X's and Z's negatives fixed. The initial two versions exchanged the negatives. Antigravity noticed that reading Z and taking the opposite room still worked on those twins. We added both diagonal cells, rather than relying on other templates to defeat this strategy. D separately tests same-room contradictions and changing a locally supported room. S retains the earlier mention control.
3. We accepted object occupancy rather than random unseen object columns and protected a fourth quartet in the design. This explicitly gives up a learned object-embedding transfer claim. A fixed pointer bias can still copy the question perfectly. We did not change the shared wire to obscure that fact.
4. We rejected the earlier suggestion that grounded-v2 was absent from the capacity calculation: `historical_groups()` calls `inv.locations(0, 5000)`, which iterates `grounded`. The [separate historical audit](../../reports/cognition/ms5e1-history.json) verified the ordered location rows. Z is unrelated as a **full key**, not necessarily in both components; the degree asymmetry calls for focal exchanges, not an assumption of symmetry.

5. On the final design pass Antigravity agreed with the 294,008-parameter count and the 434,592-request witness count and recommended explicit bare-fault legality and one-hot validation. We added both. We did **not** adopt automatic deduplication: a symmetry of an unordered world need not preserve the ordered wire or the actual source intervention. Preserve the full schedule unless a smaller design is reviewed in advance. Antigravity judged the proposal ready for design review, not execution.

## Minimal falsification ledger

For a single symbolic orientation before any room or key assignment, expand the [table](cognition-ms5e2.md#six-record-interventions) with C in order PP, PN, NP, NN. Use distinct placeholder keys, six distinct assertions per row, and the [direct evidence oracle](../../scripts/s18b_data.py) on X and Y, plus Z in A/C only. No local answer means Lookup. For each required lookup append one matching positive in each of P,N,U,V and resolve again. This gives 16 immediate and 14 lookup decisions and 56 matching-return decisions. The following counts are hand-checkable from those rows and were checked with symbolic inputs on CPU, no random seed or trained module:

| Shortcut | Counterexample | Errors on indicated subset |
|---|---|---:|
| Finish iff exactly one queried negative | A1 X must call despite one negative | 10/30 first actions |
| Local conflict iff a queried room repeats | B1 X and B2 Y have two distinct positives | 2/16 local finishes |
| For a mentioned lookup, reject any passage room | A1 X permits N; C permits the other room | 5/56 matching hits |
| Conflict iff Z lacks the returned negative | C diagonal cells contradict the rule | 4/8 C hits on X at P or N |

C is the central test. For a fixed matching `Hit(X,P)`:

| X negative | Z negative P | Z negative N |
|---|---|---|
| P | conflict | conflict |
| N | P | P |

Moving down must change the answer; moving across must not. The off-diagonal pair preserves the bag; the one-factor comparisons deliberately do not. The distractor alone and the global room histogram alone no longer suffice. Combined features can still work: subtracting the negatives of Y and Z from the global histogram recovers X's exclusion. That solves this contrast without identifying the internal computation. A model could still learn a template-specific solution. These contrasts narrow the set of explanations; they do not identify a unique algorithm.

**Open blockers:** actual balance under all exclusions, frozen-language coverage on retired keys, executable shape and isolation tests, and the full cost of repeated validation. The fourth quartet alone cannot establish future comparison capacity. No design review substitutes for these gates or authorizes execution.
