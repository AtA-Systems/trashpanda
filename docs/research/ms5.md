# MS5 · Can different cores use the same language components?

**Design stage · 21 December 2026 · COG-RQ-019.** [Decision](record/COG-J-040.md) · [MS4 result](record/COG-MS-004-Results.md) · [Research roadmap](roadmap.md). No protocol, new model, data acquisition or compute has been approved.

MS2 asked whether English and Spanish could share one core. MS5 reverses the experiment: **can we change what the system does by replacing only the core?** Keep the reading core as the reference. Train reasoning, general-knowledge and conversation cores independently. Install one at a time. Routing, concurrent cores and persistent memory are separate questions.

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

| Installed core | Evidence of the intended capability | Shortcut to exclude |
| --- | --- | --- |
| Reading reference | Follow passage edits and acknowledge absent evidence. | Answer from familiar associations despite changed facts. |
| General reasoning | Apply a supplied relation or rule to a new combination; vary a decisive premise. | Encode the conclusion instead of the premises. |
| General knowledge | Answer from independently learned facts without a supplied passage; change the entity or relation. | Let language training supply the tested fact or leak the answer. |
| Conversation | Respond appropriately to a request, correction or change of intent in a short supplied exchange. | Emit a generic agreeable reply regardless of context. |

These are candidate probes, not definitions of general intelligence. Use overlapping entities, phrasings and answer types where possible. A lookup task, one rule or a greeting cannot by itself qualify a whole core.

## First proposed comparison

Start with **reading versus one reasoning operation**, not four new training programmes. Look for a distinction already expressible on the richer reader interface. Specify which information must cross both boundaries, what the encoder may be taught and which conclusions only the core may learn. Reserve fresh worlds, constructions and combinations before fitting. Keep tasks absent from language education where claiming unseen-task transfer; otherwise call it reuse across known tasks.

- Hold the language weights, tokenization, interface and inference code fixed. No shared gradients, task-specific language adapters, raw text to the core, gold tags at inference or answer bypass. Swap cores explicitly and reinstall reading to verify unchanged outputs. Decode each core state twice without a second reasoning pass.
- Check the new core on supplied structure and the decoders on supplied meanings separately. Compare a direct task-specific control, simple lookup on predicted fields and a core ablation. Use cases where the requested operations disagree. If a bypass succeeds, the test has not isolated core use.
- Score generated meaning on EN→EN, EN→ES, ES→EN and ES→ES. Count both-correct, shared mistakes, decisive edits, stable correct answers after irrelevant edits, false refusals and rejects. Retain failures and all starts. Report paired changes, uncertainty by independent world or author, cost and active versus installed parameters.
- If the structured control fails, fix the task or core before blaming language. If it passes but the composed system fails, isolate input and output losses. If the second core passes only after changing a language partner, report adaptation, not interchange. A successful pair is evidence for that pair, not completion of MS5.

## Start the next session here

Write a capability matrix before choosing a model: one row per proposed operation, required input distinctions, required answer meanings, support in 17D and 18B, and a counterexample for every claimed gap. Inspect [17D input](../../scripts/s17d_text.py), [18B schema](../../scripts/s18b_schema.py), [system composition](../../scripts/s18b_system.py) and [18B2 feasibility](record/COG-EXP-018B2.md). Public code and reports are not a guarantee of portable trained weights.

If the bottleneck is linguistic experience, revisit [natural, synthetic and combined education](language-acquisition.md), the [three reviews](language-reviews.md), [vocabulary audit](record/COG-J-038.md) and [literature](../literature/README.md). Separate exposure from semantic alignment and test novel words separately from novel constructions. If the contract cannot carry a required distinction, more prose alone cannot repair it.

Return with a proposed contract, a minimal discriminating comparison and a decision on literal reuse versus redesign. Before execution, agree on data rights, controls, splits, seeds, numerical success and stopping rules, uncertainty and budget under the [contribution process](contribute.md). Do not reopen spent panels, unseal confirmation data or resume completed allocations.
