# MS5A · Can the frozen reader support a meaningful core swap?

[MS5](ms5.md) · [Decision 041](record/COG-J-041.md) · COG-RQ-019 · **Frozen 21 December 2026 before scoring.** Owner approved one CPU run, amended to CPU-only Colab with controller-side retrieval. No training or GPU.

The [18B comparison generator](../../scripts/s18b_data.py) supplies one comparison and a named answer. Its direct-evidence rule ignores indirect chains. The fitted reader need not follow that rule. Before training a reasoning core, ask two independent questions: **do both premises survive encoding, and does the reference reader refrain from guessing?** A correct refusal alone proves neither.

## Comparison

Use the original categorical 18B grounded-v2 generation 22 system for each start (18001–18003), not 17D, a refit or a selected 18Z reader. First verify availability, provenance, ordered labels, tokenizer, manifest and component hashes against the [18B2 parent specification](../experiments/cognition-18b2.md). Stop on missing or unverifiable artifacts. Report an availability gap, not a model failure.

Ask which of A and C ranks higher. `>` means older or heavier within a world; `?` means not specified. These are schematic examples, not evaluation items. The rightmost column is a deterministic diagnostic, **not** a trained second core.

| Paired change | First passage → second passage | Direct answers | Transitive answers |
| --- | --- | --- | --- |
| Direct reversal | A > C → C > A | A → C | A → C |
| Decisive edge | A > B, B > C → A > B, C > B | ? → ? | A → ? |
| Reconnect endpoints | A > B, B > C, D > E → A > B, B > E, D > C | ? → ? | A → ? |
| Irrelevant edit | A > C, B > D → A > C, D > B | A → A | A → A |

The second row keeps the endpoints connected but removes the inference. The third preserves each person's counts on each side of the relation. Together they challenge connectivity and frequency shortcuts. Neither establishes general reasoning. Leave longer traversal to [COG-RQ-015](record/Cognition-Questions.md).

**Materials:** 64 fresh independent name assignments per row, each rendered in both languages using repository-owned synthetic templates and familiar names. Seed 19001, balanced age/weight, endpoint order, forward/inverse wording and fact order where applicable. Include both common-source and common-target forks by reversing the edge directions. Keep surfaces aligned within each pair except the intervention. Check that the two rules recover the intended labels after rendering and that controls cannot win from order alone. Familiar direct items are calibration, not a novelty claim. Reserve these 256 pairs for diagnosis only; never use them for fitting or confirmation. No previous panels, external data or live tools.

## Measurements and decision

1. **Input:** compare predicted unordered complete facts and exact query with supplied labels, separately and jointly. Run direct lookup and a same-relation directed-path rule on predictions. Record lost premises, swapped roles and unsupported conclusions added by the encoder.
2. **Reference:** on correct structure, measure named answers on direct controls and abstention on indirect and underdetermined cases. Report any inferred answers separately from other guesses. Test both frozen decoders on supplied names and missing status independently.
3. **Composition:** use the unchanged [text-only path](../../scripts/s18b_system.py), one call and both outputs. Score exact generated answers on all four routes against the direct specification. Neither supplied fields nor diagnostic rules enter inference. Retain invalid outputs, refusals, rejects and all starts.

**Screening rule:** both members must pass. Per row and applicable language/start, require at least 52/64 pairs with exact combined input fields and 52/64 with correct direct answers on supplied structure and separately end to end. Require exact decoding of every distinct supplied answer in both languages. These are engineering floors for deciding whether a later swap is worth testing, not significance tests or an MS5 pass. Report counts and descriptive 95% Wilson intervals by world pair, not pooled across starts or languages.

- If all pass, propose a separately authorized fit of one transitive core on fresh worlds. Keep the original reader, test both on identical inputs and reinstall it to verify exact restoration.
- If only the reader fails on correct structure, consider a new direct control alongside the new reasoning core. This tests frozen-language reuse, not retention of the original reader. Do not redefine its target after observing predictions.
- If extraction, decoding or composition fails, localize the loss before proposing a redesign. A failure on this comparison does not rule out other literal swaps.

**Cap:** one Colab CPU pass, two threads, 30 minutes wall time from allocation, no fitting, GPU or network during scoring. Log hardware, elapsed time, hashes and incomplete cells. Stop at the cap or on integrity failure; no adaptive retries. Setup and verified transfer only via controller. Use [generator](../../scripts/ms5_worlds.py) and [runner](../../scripts/run_ms5a.py).
