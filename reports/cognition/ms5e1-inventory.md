# MS5E.1 · Location capacity before conformance

**Feasible for fresh multi-item worlds with familiar lexical keys. Not feasible for historically unseen evaluation keys.** All 176 keys outside the E probes were already queried in both training and B/C retention. If “no reused evaluation keys” includes *all historical retention*, stop: capacity is zero. The bound below requires explicit acceptance of E-series key disjointness plus historical world exclusions, not a waiver inferred from this inventory. No splits drawn, no model loading, inference or training. E.1 uses only retired E.0b keys, no comparisons, and costs zero new keys. D worlds and all comparison material are outside this construction.

[Counts and per-key exposure](ms5e1-inventory.json) · [Replay](../../scripts/ms5e1_inventory.py) · [Proposal](../../docs/experiments/cognition-ms5e1.md). Run `PYTHONPATH=.:src python -m scripts.ms5e1_inventory` from the repository root. Deterministic CPU enumeration, no checkpoint, sampling budget or recovery. This is an inventory of the 18B location grammar and MS5 lineage, not every occurrence of an item in other language tasks.

## Keys, room pairs and foils

Each of 26 objects × 8 colors admits 28 unordered distinct room pairs before the 18A exclusion. The bank has 50 single-item and 50 three-item polarity groups. It protects 200 item/pair combinations (including context items), **not** 200 whole keys. Foil counts are directed, excluding self; parentheses give the minimum per key. They are pool counts, not counts within a split.

| After exclusion | Keys | Legal key/pairs | Same object, other color | Same color, other object |
|---|---:|---:|---:|---:|
| 18A pairs | 208 | 5,624 | 1,456 (7) | 5,200 (25) |
| E.0 | 192 | 5,192 | 1,280 (3) | 4,448 (21) |
| E.0b and E.1 | 176 | 4,760 | 1,104 (3) | 3,696 (21) |

E.0 had 384 distinct language-specific passage/question prompts and 32 question strings. E.0b had 6,400 language-specific passages and 32 questions; 102,400 within-language offline crossings are not independent observations. Their whole key sets are excluded in every role, not just on relevant requests. Predicted hallucinations are not input assignments.

## What was already seen?

Replayed grounded-v2 steps 0–4,999 (location rows retained by the frozen-language education and familiar reader stream), then the polarity subsequences of B.1, B.2, B.2b, C.1–C.4. These use the original starting steps and exact bilingual prompt deduplication; people exclusions cannot hit `items:` groups. Repeated panels count once. Exposure means present in the stream or panel, not successful extraction or a claim that every diagnostic invoked an encoder. A prompt is `(language, passage, question)`; translations count separately. A complete 18B group is the unordered set of **all passage items**, ignoring question, order, rooms and signs.

| Source | Rows | Distinct prompts | Question strings | One-item / three-item groups | Key/pairs |
|---|---:|---:|---:|---:|---:|
| Training | 20,000 | 36,094 | 416 | 208 / 9,969 | 5,619 |
| B/C retention | 1,408 | 2,816 | 416 | 205 / 709 | 2,235 |

476 retention prompts and 205 singleton / 5 triple groups overlap training. Among 4,760 legal E-unretired key/pairs, just five were absent from training and two remain after retention. A new room assignment is not evidence of a new lexical association. Restricting all members to E-unretired keys gives:

| Cumulative group exclusion | Singletons left | Triples left |
|---|---:|---:|
| Before history | 176 | 893,200 |
| 18A complete groups | 132 | 893,171 |
| Training | 0 | 887,193 |
| B/C retention | 0 | 886,767 |

For two statements about the queried key, 5,928 positive-first, 5,909 negative-first and 9,520 ordered two-negative assignments have exact prompts unused in **both** languages against training and retention after 18A pair exclusion. None is a fresh singleton group. Question-only inputs also reuse familiar strings. Treat these as controls, not new historical groups. Requiring fresh singleton groups for every contrast would stop the plan.

## Constructive E.2 lower bound, not a reservation

18 objects retain all eight colors. In bank order, take complete quartets of those objects crossed with complete quartets of colors: eight disjoint 4×4 blocks. Within each block classify cells by `(row + column) mod 4`: four requests, two pools of four distractors each, four fault keys. Each row and column contains every role. For each request the audit checks that one distractor can share its object and the other its color, with a separate same-object and same-color fault available. Use those faults also for deliberately wrong arguments. Matching returns reuse the request, misses need no new key; keep store filler within the block. No uncounted auxiliary keys.

For each request at least one such distractor pair gives a fresh triple with the request and another fresh triple replacing it with a third distractor for absent-item evidence. Both passage groups avoid the entire ledger above. Their four-key union admits at least 24 common legal room pairs, including at least five edges of the E.0b cycle. Use the same pair across matched sign/support edits; two exclusions still leave six possible consistent rooms for changed hits, plus excluded-room hits, miss and wrong-key controls. Even checking a third returned room against the queried item's one possible reserved pair removes at most one of those six. Neither changed stores nor order/sign variants create independent groups.

A **count** of 4/2/2 blocks for education/validation/confirmation therefore supports 64/32/32 total keys, including 16/8/8 request keys, 32/16/16 distractors and 16/8/8 fault keys, leaving 48 outside the bound. No block was assigned to a split. This proves combinatorial room, not sample adequacy, shortcut resistance, language coverage or learned performance. Before fitting, freeze actual assignments, balance roles and actions, randomize store versions, audit cycle cues and pass the separate coverage decision. Broader-room or position claims do not follow from this count.
