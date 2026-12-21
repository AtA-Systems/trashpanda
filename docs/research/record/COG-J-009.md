# 009 — How do we separate wording from reasoning depth?

[COG-J-009 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

Recorded: 2026-12-14 UTC · Design decision for COG-EXP-012 · [COG-RQ-006](Cognition-Questions.md) · [Issue #81](https://github.com/AtA-Systems/trashpanda/issues/81) · [Follows 008](COG-J-008.md)

The original English input gap was 17.5 percentage points. It did not isolate the encoder: the structured path supplies the roles of words, the task mix included memory and wording varied with depth. Repeating the old evaluation, or improving the encoder first, would not tell us why.

**Candidate design.** Give the same M1 checkpoint four renderings of each new world (two languages × two wordings) and the equivalent structured input. Keep depth fixed within a pair. Test both decoders, then separately supply a reference mask or a projected correct answer. The latter checks decoding from ideal slots, not translation quality. The correct answers are identifiers shared across languages.

**Why not depths 1–8?** Regenerating the three M1 datasets reproduced their original hashes. The union of their training data already contains all 64 one-step variable assignments. At eight graph hops, the generator always returns to the start. We propose using depths 2–7 for both tasks. Revisit the endpoints if a new generator can supply fresh one-step assignments and nontrivial eight-hop paths under a compatible vocabulary.

**Before scoring.** The candidate has 384 validation and 3,072 test worlds, not 13,824 independent samples. It excludes every prior graph and ordered instruction sequence, ignoring the query. Review the proposed margin and controls, verify the original checkpoint bundles, and agree on a cost ceiling before execution. No model result is reported here.

[Design and analysis](https://github.com/AtA-Systems/trashpanda-research/blob/bb778411851ab6195242713de6154e688cd36873/docs/experiments/cognition-interface-fidelity.md) · [Split and source hashes](https://github.com/AtA-Systems/trashpanda-research/blob/bb778411851ab6195242713de6154e688cd36873/reports/cognition/interface-fidelity/candidate.json) · [Review](https://github.com/AtA-Systems/trashpanda-research/pull/1) · [Discussion](https://github.com/AtA-Systems/trashpanda/discussions/86)
