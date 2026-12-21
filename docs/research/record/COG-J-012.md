# Journal 012 · Lookup is not traversal

[COG-J-012 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

2026-12-14 · COG-MS-002 · [Previous decision](COG-J-011.md) · [13A findings](COG-EXP-013A.md) · [Discussion #86](https://github.com/AtA-Systems/trashpanda/discussions/86)

**Why start with data?** Before adding a new query channel, we needed to see what the old architecture could learn when the same facts supported different correct answers. We compared replacing one duplicated question with a contrasting one. All models used structured inputs to remove language errors from this test.

**What survived the test?** The core can use a requested variable to select among several assignments. Exposure to suitable examples explained most of that gain. But selecting a branch by label and then using the selected node to find a destination remained unreliable. More diverse questions helped a little without solving it. We cannot infer that the model ignored the question at every intermediate step: we recorded final answers, not causal traces of internal decisions.

**Proposed 13B.** Compare the current mixed rows against a separate, persistent query representation on fresh worlds. Keep the actual facts, question information, supervision and optimization budget matched. Report changes in parameters, active slots and computation. Include a direct one-hop graph lookup, a two-hop task, and a length shift; counterbalance which hop distinguishes the questions. Keep variable lookup as a positive control. Test swapping the query while holding facts fixed, and changing a relevant versus irrelevant edge while holding the query fixed. Measure both-correct answers and whether the supervised intermediate state selects the right branch. Hold out labels in new combinations, not just different entity names.

**Alternatives and revisit conditions.** If the branch is correct but the destination is wrong, prioritize query-conditioned recurrent use of the working state in 13C. If the branch itself is wrong, investigate representation, supervision and training coverage before adding more steps. The 400-update result cannot exclude a longer-training explanation; a matched learning-curve comparison remains open. Do not infer that query separation solves language binding. In 13D, reintroduce independently trained text interfaces and generated answers with structured controls. Preserve the integrated POC as the goal; no deployment or scaling decision follows from this study.
