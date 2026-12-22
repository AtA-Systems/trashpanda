# MS5 · Can different cores use the same language components?

**First reversible bilingual core swap passed · 22 December 2026 · COG-RQ-019.** [Progression](record/COG-J-040.md) · [Scope decision](record/COG-J-041.md) · [MS4 result](record/COG-MS-004-Results.md) · [Research roadmap](roadmap.md). [MS5A](../../reports/cognition/ms5a.md) failed on multiple comparisons. [MS5B.1](../../reports/cognition/ms5b1.md) recovered their premises by splitting sentences but lost other reading capabilities. [MS5B.2](../../reports/cognition/ms5b2.md) improved whole-passage comparison extraction with and without directed chains in education. Neither arm passed every gate at 5k. [MS5B.2B](../../reports/cognition/ms5b2b.md) qualified the longer-trained C encoders across all starts. [MS5C.1](../../reports/cognition/ms5c1.md) trained new direct readers, but none qualified on supplied evidence. [Decision 048](record/COG-J-048.md).

MS2 asked whether English and Spanish could share one core. MS5 reverses the experiment: **can we change what the system does by replacing only the core?** Keep the reading core as the reference. Train reasoning, tool-use (for external knowledge) and conversation cores independently. Install one at a time. Routing, concurrent cores and persistent memory are separate questions.

## The first decision: what can the existing languages express?

Suppose a passage says the red cup is in the kitchen and a rule says every kitchen item belongs in storage. Reading must recover the current location; reasoning must derive the destination. A reader that drops the rule before the core sees it makes the second task impossible, even if it can pronounce both room names. Conversely, a decoder restricted to room names cannot express a person's name even if the core knows it. These are illustrative distinctions, not evaluation items.

**Working hypothesis:** a more general language encoder will be needed. Test that rather than assuming that more parameters, a larger vocabulary or pretraining will fix it. The answer representation and decoders can be equally restrictive. A matching tensor shape is not a shared meaning.

| Starting point | What to reuse | What not to infer |
| --- | --- | --- |
| [MS3 Bridge](record/COG-J-033.md) | Independent refits, three parents and a composition control. | 2,524,362 parameters is a historical reference, not a required size or interchangeable semantics. |
| [17D and CLI](../experiments/cognition-17d.md) | A complete specialist, one core call, separate decoders, learned versus deterministic lookup. | Three statements, 128 objects, eight colors, eight rooms and ten answer codes cannot cover arbitrary requests. |
| [18B](evidence/18ab.md) | Seven fact records and a query, supervised fields, shared interface, frozen-partner diagnostics. | A more expressive set of 118 concept IDs still bounds meaning. Gold fields can solve part of the task. |
| [18X/Y](evidence/18xy.md) and [18Z](evidence/18z.md) | Wording controls, independent fits, cost accounting and paired measurements. | Wide recovered all facts on 725/1,920 unfamiliar pairs and both answer languages on 1,128/1,920. Neither score tests new cores or independent human prose. |

## Keep two claims separate

1. **Literal reuse, the [original MS5 question](../roadmap/modular-cognition.md#ms5-interchangeable-reasoning-cores).** Inventory the actual MS4 components and preserve the specialist unchanged. For each proposed task, identify two inputs that require different outputs. Can the public contract distinguish them and express both answers? Document any unavoidable collision or missing answer as a limitation of that contract. Distinguish this from a learned encoding error or unavailable checkpoint. Test feasible overlap without calling that full coverage.
2. **Reuse after one redesign, a proposed amendment.** If necessary, define a broader common contract and train independent English and Spanish encoders and decoders once. Establish a compatible reading reference first. Freeze and identify those four language components before fitting the additional cores. Changing even one tokenizer, adapter, answer lexicon or decoder for a new core starts a different comparison. Success would demonstrate reuse of the new generation, not retroactive compatibility with 17D.

## What each core must contribute

This is a preliminary capability matrix, not measured performance. The [17D input and answers](../../scripts/s17d_text.py) and [18B event semantics](../../scripts/s18b_data.py) constrain both sides of a swap. Check all four rows before proposing a replacement contract; build only one comparison at a time.

| Operation | Distinction and required answer | 17D | 18B |
| --- | --- | --- | --- |
| Read direct evidence | Move a red object between two rooms; return the stated room or acknowledge missing evidence. | Supported within its three-statement grammar. | Supported by `at` facts and room/status answers. |
| Infer a comparison | Change A > B > C to A > B < C; answer A versus unknown for A vs C. | No comparison fields or named answers. | Two comparisons, a query, names and missing status fit. The original encoders lost premises. Refits improved extraction but were unreliable across starts. |
| Query a known source | Ask for X rather than Y with no passage; issue distinct calls and answer from the returned record. | Requires a passage; cannot emit calls. | The [schema](../../scripts/s18b_schema.py) requires a fact and the [runtime](../../scripts/s18b_system.py) has no call/result exchange. Even a room-valued answer does not fix this. |
| Follow a correction | Reverse which of two room assignments the same speaker retracts; return the surviving room. | Two assertions cannot mark a retraction. | Room answers fit, but the same two `at` facts lack speaker and retraction links. Record position alone does not encode those links. |

### Evidence and shortcuts

| Installed core | Evidence of the intended capability | Shortcut to exclude |
| --- | --- | --- |
| Reading reference | Follow passage edits and acknowledge absent evidence. | Answer from familiar associations despite changed facts. |
| General reasoning | Apply a supplied relation or rule to a new combination; vary a decisive premise. | Encode the conclusion instead of the premises. |
| Tool use | Form a call to one known source and follow changed evidence without changing weights. | Memorize the answer, ignore the result or let an adapter answer the question. |
| Conversation | Respond appropriately to a request, correction or change of intent in a short supplied exchange. | Emit a generic agreeable reply regardless of context. |

These are candidate probes, not definitions of general intelligence. Use overlapping entities, phrasings and answer types where possible. A lookup task, one rule or a greeting cannot by itself qualify a whole core.

## External knowledge through one known tool

**MS5 requires one known tool, not mastery of a tool ecosystem.** Teach how to query and use evidence. Do not train on the target factual associations or require a model devoid of incidental world knowledge. Hold the query fixed and substitute the source record, remove it or return an irrelevant hit. Inspect arguments, evidence use and both generated answers; a correct guess without a supported call does not count.

A versioned, read-only structured lookup is the smallest candidate. Wikipedia is an alternative, not an additional gate. If the tool retrieves prose, the frozen language system must read it; an adapter that extracts the answer tests a different capability. For a redesigned system, specify one shared bounded runtime before fitting: a core can finish immediately or request evidence and then finish. Charge all calls. Decode one final state twice. Adding this runtime is **not** literal reuse of the original one-pass system.

**Directional only:** on the same tool, vary the supplied argument description and order, with a matched misleading-description control in a sandbox. Look for more valid, semantically correct calls with informative descriptions than with scrambled ones. Report ties, regressions and uncertainty; no minimum effect or milestone veto. Multiple-tool proficiency and unseen-tool transfer belong to [COG-RQ-020](record/Cognition-Questions.md), not MS5.

## First proposed comparison

Start with **reading versus one reasoning operation**, not four new training programmes. Use direct evidence versus transitive comparison on identical 18B inputs. The [frozen reader check](ms5-preflight.md) stopped this comparison before fitting. For a future proposal: Specify which information must cross both boundaries, what the encoder may be taught and which conclusions only the core may learn. Reserve fresh worlds, constructions and combinations before fitting. Keep tasks absent from language education where claiming unseen-task transfer; otherwise call it reuse across known tasks.

- Hold the language weights, tokenization, interface and inference code fixed. No shared gradients, task-specific language adapters, raw text to the core, gold tags at inference or answer bypass. Swap cores explicitly and reinstall reading to verify unchanged outputs. Decode each core state twice without a second reasoning pass.
- Check the new core on supplied structure and the decoders on supplied meanings separately. Compare a direct task-specific control, simple lookup on predicted fields and a core ablation. Use cases where the requested operations disagree. If a bypass succeeds, the test has not isolated core use.
- Score generated meaning on EN→EN, EN→ES, ES→EN and ES→ES. Count both-correct, shared mistakes, decisive edits, stable correct answers after irrelevant edits, false refusals and rejects. Retain failures and all starts. Report paired changes, uncertainty by independent world or author, cost and active versus installed parameters.
- If the structured control fails, fix the task or core before blaming language. If it passes but the composed system fails, isolate input and output losses. If the second core passes only after changing a language partner, report adaptation, not interchange. A successful pair is evidence for that pair, not completion of MS5.

## Start the next session here

Preserve [MS5D](../../reports/cognition/ms5d.md) and its locked components. The 22 standalone comparison groups and both 320-group swap splits are spent. Read [E.0](../../reports/cognition/ms5e0.md), the [hallucination review](../../reports/cognition/ms5e0-review.md) and [E.0b](../../reports/cognition/ms5e0b.md). Both sets of 16 diagnostic location keys are retired. [E.1](../../reports/cognition/ms5e1.md) passed scripted runtime and restoration checks on retired fixtures. [Decision 056](record/COG-J-056.md) holds E.2: all remaining keys appeared in earlier evaluation. The [post-run audit](../../reports/cognition/ms5e1-review.md) fixes malformed-answer handling and checks role rotation. Review the E.2 proposal: fresh multi-item assignments and object-disjoint tool splits with historically familiar keys. Do not claim singleton reliability or silently repair inputs. No tool training is authorized.

Follow the [contribution process](contribute.md) before execution. Do not reopen spent panels, unseal confirmation data or resume completed allocations.
