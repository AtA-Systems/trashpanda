# MS5E.2 · When should a core ask for external evidence?

**Revised proposal, not an execution lock.** COG-RQ-019. No split drawn or reserved, no training or GPU authorization. [E.1 contract](cognition-ms5e1.md) · [Evidence and limits](../../reports/cognition/ms5e1-review.md) · [Co-design and counterexamples](cognition-ms5e2-review.md).

## The claim and its limits

Can one freshly trained specialist, on **supplied categorical events**, finish locally when it should, request an exact key otherwise, and change its answer with the returned evidence? Test this on the same inputs under different hidden stores, and on the same returned record under different local exclusions. A correct room reached through a wrong action fails.

Objects will be disjoint across tool splits in every role. Colors, rooms and historically familiar language keys are allowed: [all 176 remaining keys](../../reports/cognition/ms5e1-inventory.md) appeared in prior training and retention. The new core sees object identity only through equality and copying. Transfer under renaming is therefore an architectural constraint, not learned lexical generalization. The study does not establish general reasoning, an internal causal mechanism, flexible argument selection, understanding prose tool descriptions, or bilingual interchange. The latter requires a separate E.3 swap and new comparison capacity. The original one-pass path remains unchanged.

## Capacity before assignment

Use **one whole four-object quartet each** for education, validation and confirmation; leave a fourth untouched by E.2 for possible E.3 use. This is a capacity requirement, not a designation of specific objects. It halves the earlier proposed training inventory. No use of the fourth quartet for pilots, selection, fillers or faults. No guarantee that E.3 can run follows from this count.

The [offline bound](../../scripts/ms5_role_capacity.py) found four disjoint quartets of complete objects × eight colors. Each has 32 keys rotating through query, context and both fault roles. Each affords **32 same-object, 32 same-color and 32 absent-query triples**. A group is the unordered set of three full passage keys, not a rendering, query, room assignment or store. Exclude 18A groups, grounded-v2, historical B/C groups, the 32 retired E keys in every role, and any other split's groups. Bare controls reuse question forms, not new groups. Before drawing, freeze seeds, deterministic ordering and a no-substitution rule. Independently recheck the [historical ledger](../../reports/cognition/ms5e1-history.json) and all role, lexical, prompt, group and room exclusions. Stop on infeasibility.

For each triple require **both** local-room regimes: adjacent and distance three in the frozen eight-room cycle. In each choose distinct local rooms P,N and two distinct outside rooms U,V. Check all six unordered pairs among these four rooms against 18A for every involved key, including fillers and faults. The [count](../../reports/cognition/ms5e1-roles.json) establishes at least six adjacent and seven distance-three choices per triple with the witness's listed keys, **not** global balance, all permutations of arbitrary fault keys, text coverage or the final assignment. Use only already checked keys as fillers. Balance direction, rooms, fault offsets and positions; inventory actual frequencies and stop if the required coverage cannot be met. No fixed room as a function of key.

## Six-record interventions

X and Y are distinct keys sharing exactly one component. Z is a third full key, **not** necessarily disjoint in both components. The rotation can make one focal key share a field with both others. Apply every table below with X/Y exchanged, both P/N orientations, and both room regimes. Ask about **both focal keys on every member**. Also ask Z on A and C to test three-assertion conflict; Z is not a third lookup target on other rows. Require both decisions at both focal positions and audit by component-overlap degree. For absent groups, use the witness rectangle: for missing Q=(o,c), set X=(o′,c′), Y=(o,c′), Z=(o′,c), with both primed components different. Use the same tables and exchanges but ask only Q; both one-field foils are present. Bare Q has no passage. No one-statement passage is admitted.

`+P` asserts room P; `−P` excludes it. `L` means look up, `!` means finish with conflict, and a room letter means finish locally. Each row has six assertions; the last column scores X,Y before any dispatch.

| Edit | X | Y | Z | X,Y |
|---|---|---|---|---|
| S1 · original support | +P −N | −P −N | +P −P | P, L |
| S2 | −P −N | +P −N | +P −P | L, P |
| A1 · unequal counts | −P | +P −N | +N −P −N | L, P |
| A2 | +P | −P −N | +N −P −N | P, L |
| B1 · two positive rooms | +P +N | −P −N | +P −N | !, L |
| B2 | −P −N | +P +N | +P −N | L, ! |
| C(r,s) · scoped exclusion | −r | −P −N | +P +N −s | L, L |
| D1 · distinct rooms | +P −N | +N −P | −P −N | P, N |
| D2 · same-room conflict | +P −P | +N −N | −P −N | !, ! |

**C is the full 2×2**: r and s independently take P or N. Keep query X and `Hit(X,P)` fixed. When r=P require conflict; when r=N require P, regardless of s. Reverse the test with `Hit(X,N)`. Moving only Z's negative must not change the result. The off-diagonal pair preserves the bag but alone admits “use the opposite of Z's negative.” The two diagonal cells break that shortcut. Keep all four, including the intentionally non-bag-matched one-factor edits. Cross the same cases with the absent query so either room is then permissible.

S/A/B/D twins and the off-diagonal C pair preserve the key, sign and room bags, including sign-by-room counts. Keep a common six-position permutation within each contrast, including all four C cells. Verify supplied records, bilingual word bags and tokenizer bags for the matched edits; distinguish these from deliberate bag changes. Counterbalance sign order and position independently of labels. Freeze two distinct orderings per contrast, one the reverse of the other, and require the same decision. Repeated versions, equivalent edits and permutations count once per group, never as additional independent observations.

## Source interventions and scoring

Keep the [bounded runtime](../../src/trashpanda/cognition/lookup.py) policy-free. The first invocation sees only original events and Initial. A supported room or local contradiction must finish immediately, unchanged across an empty and a misleading store, with zero source access. No positive evidence for the full query key requires exactly one lookup of both fields. Record actual actions, charges and state transitions, not just answer strings.

For **each** call-required input, run the following hidden versions with identical first-turn events. For each bare key use a four-room set checked jointly for that key, both outside fault keys and all fillers; reuse the legality witness from a triple where it is a focal query. Require identical first action and arguments throughout:

1. Matching hits at P, N, U and V. Return the room unless the queried key excludes that room, then conflict. The distinct permissible U/V hits must yield distinct answers.
2. A miss → unspecified. Keep other entries present. Version IDs are opaque and never model inputs.
3. For each of the four rooms, a wrong object with correct color and a wrong color with correct object → unspecified, even if the room is excluded. Include the rotation's outside-passage foil on each axis and every eligible in-passage one-field foil where present. Report these strata separately. Do not require a nonexistent in-passage foil for a bare question or on an unavailable axis.

Use an immutable map with distractors and a separate, precommitted fault-source double for irrelevant returns. The latter replaces the response only for its specified request; every other emitted valid key is executed literally against the map. Neither source reads events, predicted answers or gold labels. The executor never fixes arguments, computes relevance, suppresses a response or supplies a fallback. A miss differs from a malformed response. Require one second invocation on the original wire after each valid response. A second request is a failure and must never dispatch. Rejections stay in the denominator.

## Specialist: separate copying from deciding

Fresh [equality core](../../scripts/s18b_model.py) variant; no legacy weights, encoder/decoder gradients, task labels, recurrent state, source access or query-derived argument wiring. The original seven facts, eighth query and their masks are untouched. Inside this specialist only:

- In the record projection replace the 128 theme coordinates with one occupancy scalar. In the return projection use one object-occupancy scalar plus the original 128-wide color and room channels. On Initial and Miss the return payload is zero. The location-only schema makes theme the object slot. Preserve raw one-hot fields for all equality operations and argument copying. Empty fields never match.
- Retain all 8×8 record-to-query equality features. Add a bias-free projection of all 3×8 return-to-record equalities to each record before the existing normalization. Add one visible state token before the five answer prompts, using the **shared** 96-wide LayerNorm on the projected payload, then a learned Initial/Hit/Miss embedding. No relevance bit, exclusion flag, identity-specific object embedding or action mask. Preserve answer logits and both transformer blocks.
- From the first final answer-prompt hidden state produce two action logits and two independent 64-position pointer distributions. Include all eight fields of all eight records, blanks included. Require each 128-vector to be exactly one-hot in the valid concept range or all-zero; reject malformed vectors rather than rounding. Recover IDs by one-hot position, mapping zero vectors to padding. Sum probability by ID in deterministic slot order; break ties by earliest contributing position, never numeric ID. No type filtering. Reject nonfinite outputs, invalid requests and out-of-range answer IDs anywhere, even after END. Decode meaning only through END.

| Component | Parameters |
|---|---:|
| Equality base less 127×96 theme weights | 254,134 |
| State kind, payload (257×96), returned comparisons (24×96) | 288 + 24,672 + 2,304 |
| Action and pointer heads with biases | 194 + 12,416 |
| **Proposed total** | **294,008 (+27,682 vs legacy)** |

Require executable parameter and shape tests before freezing. Fixed pointer biases at the query's object and color slots can solve argument copying. Include that explicit baseline, report arguments conditional on a call and unconditional exact actions, and make **no claim of flexible argument selection**. The tests of learning concern when to call and what evidence to accept.

## Stop gates before training

1. **Symbolic challenge.** Independently compute the truth table and check all crossings. Each proposed shortcut must fail enough groups to miss qualification, not just one example: always/never call, mention-only, exactly one queried negative, fact-count only, same-room conflict only, single-field matching, blind copying, any passage room given mention, opposite of Z's negative, role/position/degree alone, and wrong-key/right-room. Retain witnesses and full counts. Test answer rescue, invalid endings and repeated requests separately. Inspect residual color/room/geometry cues; a finite suite cannot rule out every strategy.
2. **Language feasibility, separately authorized.** Preregister disposable retired-key fixtures only, covering both geometries, S–D including all four C cells, absent and bare queries, both room regimes, sign and position changes. Include queries for one- and three-record keys within six-record passages. Check tokenizer round trip and length first. Then require exact predicted query and premise multiset, reference decisions on predictions and both decoded texts for each start/language. These new shapes may fail. Stop rather than dropping rows, repairing fields, spending a future split or fitting through failures. Prior synthetic controls do not satisfy this gate.
3. **Isolation and costs.** On synthetic inputs interleave unrelated requests, change their order and compare with isolated runs. Require exact states, actions, logits and costs for identical inputs; verify no residual cache or buffer drift. Reverse object IDs by a bijection within the test bank, consistently relabeling inputs, store and faults. Require bit-identical action, pointer-position and answer logits, invariant finishes and correspondingly renamed pointer IDs, including tied logits and bare padding. Test both reference and batched execution for parity before any batched scoring. Benchmark the **full** crossed schedule before fixing hardware, time, memory and storage caps. No automatic thinning if over budget.
4. **Custody.** Before any fitting, separately approve and hash-lock sources, historical exclusions, actual assignments, balancing ledgers, fixture order, all stores and fault doubles, labels, training stream, seeds, gates and costs. Isolate sealed confirmation and its source versions from training and selection. Preserve all partial attempts, snapshots and release records. No replacement seeds, altered thresholds or reopened panels.

### Cost warning

The literal crossing is large. Per switch triple and base layout there are 16 immediate finishes and 14 calls over the 12 table rows, including Z on A/C. Multiply by 16 (two room regimes × two orientations × two focal assignments × two orders). Each finish has two versions. Each call has 13 base versions (four matching, eight outside faults, one miss) plus four per eligible in-passage foil, giving 17–21. An absent triple has 12×16 calls at 21 versions; a bare key has 13. Thus a whole validation or confirmation quartet costs **405,920–463,264 requests per snapshot** before isolation checks. In the proposed witness rotation one focal key has two in-passage foils, the other one. Exchanging X/Y gives 19 versions per call on average: 64×4,768 + 32×4,032 + 32×13 = **434,592 requests per snapshot**, or **52,151,040** across 40 validations for each of three starts. These are execution counts, not independent observations. Mark symmetric repeats explicitly (notably C and D); keep all scheduled executions and count each group once. Identical local facts and query need not mean identical source versions. Throughput is a real feasibility gate. Never silently prune, cache away dispatches or use gold routing. If the full schedule is impractical, propose a smaller balanced design and review it **before** drawing or scoring.

## Proposed learning and decision rule

Seeds 18001–18003, independently initialized, deterministic FP32, 200k updates per seed, 24 transitions per update (8 initial Finish, 8 initial Lookup, 8 returned Finish). AdamW with weight decay 0.01, norm clip 1, [MS5C.2 decay](../../scripts/train_ms5c2.py) after 50k; snapshot every 5k. Balance family, query role, call reason, return type and room strata on a frozen stream. Give single-negative A1 and C explicit equal sampling weight within the single-negative stratum; do not let two-negative or repeated store versions dominate. Train action cross-entropy plus mean argument-ID NLL on Lookup or mean answer cross-entropy through END on Finish. Supervised returned states are training examples only. Validation and confirmation follow actual model actions, not forced calls.

A triple succeeds only if **all** required edits, both orientations, queries, orders, regimes, versions, arguments, states, costs and terminal meanings pass. A bare key succeeds only across all its versions. Report S/A/B/C/D separately within each axis and absent groups, including the complete C factorial. Keep first-action, conditional argument, relevance, exclusion, local-conflict and end-to-end measures separate. No credit for an accidentally correct answer. No pooling across starts, versions or translations.

Select each start by highest unweighted mean of complete same-object, same-color, absent and bare fractions on validation; ties by lower mean initial supervised validation loss on distinct initial wires, then earlier step. No gold second turn in validation. Report 50k and 200k validation separately. Late stability: final ten validation macros within one percentage point and counts within one group per family; not convergence or a selection override.

Lock all 40 snapshot hashes per start, validation traces and three selected hashes before unsealing. Restore and verify selected weights. One exclusive confirmation start marker, no retry. Archive actual observations, errors and per-block hashes for offline replay, never recreating missing observations from source tables. Proposed **confirmation only**: every start ≥31/32 complete groups separately for same-object, same-color, absent and bare; also publish and check ≥31/32 complete C groups separately on each triple family. The C gate is implied by the full-group gate, not additional evidence. Require zero integrity failures, zero second dispatches, statelessness and equivariance checks. Show every failure by item, room, color, degree and error type and common successes across starts. A quartet contains four objects, not 32 independent objects. These are engineering gates, not population confidence bounds.
