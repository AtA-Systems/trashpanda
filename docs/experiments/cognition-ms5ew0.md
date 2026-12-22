# MS5E.W0 · Symbolic inventory lock

22 December 2026. [Design review](cognition-ms5ew.md). CPU arithmetic only, one thread, deterministic enumeration, no seed, 600 s cap. No model, language examples, real inventory draw, trial split, assignment, reservation, training, hardware benchmark or change to [E.2](cognition-ms5e2-language.md). Freeze the protocol, audit, dependencies and tests before counting. Retain the receipt and report a failed bound as such.

## Candidate universe

Start from the exact [anonymous rotation](../../scripts/ms5e2_cases.py). Compare its existing schedule to the union of these anonymous candidates: multiply every color index modulo eight by 1 or 3 (both bijections), and independently translate every room index by 0 through 7. Keep object handles and all original layouts, orientations, twins, local edits, queries, returns and costs. Include the original 32 bare controls once, not once per transform. No alternate rotations after seeing the counts. These are capacity candidates, not data assigned to different uses.

## Equivalence and checks

For each initial input retain ordered (object, color, room, sign) records and query key. All predicates and other fields are fixed, with trailing blank facts to seven; no-passage is distinct. Compare literal, first-appearance object numbering, then minimum over fact permutations with first-appearance numbering. For efficiency minimize instead over bijections of **present** handles to consecutive integers and sort complete records for each; a lexicographic minimum uses the lowest available handle at first occurrence. Check against exhaustive record permutations in tests. Include the query in the mapping; when multiple minimizing maps tie, minimize the extension over all of them. For a return retain miss versus actual hit payload, including equality to initial handles and unseen objects. No target, version, family, query role, latent source or expected action in these signatures. An immediate finish has no second input.

Keep each full group indivisible. Join all groups sharing any normalized initial; a returned input contains that initial, so cannot bridge otherwise disjoint components. Stream by a necessary invariant: unordered canonical three-key shape and the unique start of either an undirected adjacent or distance-three room pair (both regimes stay together). Prove each case yields that invariant from its visible facts; bare inputs bucket by color. Count distinct inputs, cross-group shared signatures, component sizes and aliases within each level. Separately report the stronger limit when an entire unordered canonical triple cannot recur at any rooms. Never call joint-combination novelty whole-triple novelty.

## Capacity decision

Ask whether the joint criterion can support at least three disjoint collections of 32 non-bare components **per family**, with balanced marginal colors and rooms and all roles, edits, and return types. Count complete cyclic orbits of eight components translating color and room together. Check coverage within every orbit; show a counting bound, not a split. Require distinct room starts per color within each candidate collection to be possible. Retain bare controls separately, never as evidence of novel normalized keys. Inspect alias multiplicity; do not promote the old qualification rule. Stop if no bound is demonstrated.

Recheck direct meanings against the oracle, version and fault counts, the eleven named shortcuts, and the fixed query-copy limitation. Keep every version and object rotation in inventory costs. Report projected cost including all aliases, not measured model throughput. No move to fitting on the basis of this inventory.
