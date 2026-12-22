# MS5 · Can different cores use the same language components?

**Closed · [Decision 068](record/COG-J-068.md) · COG-RQ-019.** [Milestone summary](milestones/ms05.md) · [Original scope](record/COG-J-041.md) · [MS4 reference](record/COG-MS-004-Results.md) · [Study records](experiments.md)

MS2 used English and Spanish to test whether interfaces could share one core. MS5 reverses that controlled test: **can we change what the system does by replacing only the core?** Keep the reading core as the reference. Train reasoning, tool-use (for external knowledge) and conversation cores independently. Install one at a time. Routing, concurrent cores and persistent memory are separate questions.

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

## Natural back-and-forth conversation

**Stopped at the [F.0a language screen](record/COG-EXP-019F0.md) · [COG-J-067](record/COG-J-067.md).** The [bounded design](record/COG-J-066.md) asked: Can a conversation core use the previous topic to resolve a short follow-up, then accept a change of intent? Keep the scene fixed and answer with existing room meanings. The assistant need not ask a clarification question, revise facts, chat freely or remember anything across sessions.

### One short exchange

These are illustrative meanings, not selected evaluation items or measured decoder outputs.

| Turn | English | Spanish |
| --- | --- | --- |
| User | Where is the black notebook? | ¿Dónde está el cuaderno negro? |
| Assistant | The kitchen. | La cocina. |
| User | And the yellow one? | ¿Y el amarillo? |
| Assistant | The garage. | El garaje. |
| User | Sorry, I meant the yellow pen. | Perdón, quería decir el bolígrafo amarillo. |
| Assistant | The bedroom. | El dormitorio. |

Keep the same scene but start with the black pen. Now the identical follow-up should select the yellow pen, not the yellow notebook. Vary the rooms independently of topic and order. The correction changes what the user meant, not where an object is. A fully specified correction alone would be ordinary reading; the matched follow-up is what tests context.

### What the current interface can and cannot express

This is a static review of the deployed 18B categorical path, not an inference result. Distinguish missing inputs, missing declared meanings and unmeasured behavior of learned weights.

| Boundary | Current contract | Consequence |
| --- | --- | --- |
| Text → records | [`predict_fields`](../../scripts/s18b_system.py) encodes a passage and a question separately. The [schema](../../scripts/s18b_schema.py) carries up to seven fact records plus one query, with predicate, agent, theme, color, recipient, place, polarity and value. | A complete object/color question fits. The question encoder cannot see the preceding assistant question. A core could in principle combine a partial query with history **if** both survive encoding. No explicit role, turn, pending request, reference link or revision target is defined. Agent and recipient are roles in a described event, not automatically the speakers. |
| Across turns | [`System.read`](../../scripts/s18b_system.py) has no conversation handle or previous-reply argument. The [lookup runtime](../../src/trashpanda/cognition/lookup.py) starts each request at `Initial`; a `Hit` or `Miss` is a source reply, not a user turn. | It cannot distinguish histories omitted from identical calls. A host can supply a transcript as text, but whether the frozen encoder preserves its distinctions is unknown. Presenting prior turns or retaining state would need an explicit contract. |
| Core → answer | The [answer codec](../../scripts/s18b_schema.py) accepts up to four meaningful concept IDs followed by END in five positions. The 118-label inventory includes rooms and missing/conflict statuses. [Answer supervision](../../scripts/s18b_data.py) maps meanings to bilingual answers, not assistant dialogue acts. | A room answer fits. No agreed code means “ask which color,” identifies the alternatives as a question, or requests a repair. “Not specified” ends the answer; it does not ask the user to choose. A source lookup is not a clarification. |
| Answer → text | The [decoder](../../scripts/s18b_model.py) generates tokens from the answer wire, with at most 32 generation steps including termination. It does not see the user, transcript or event wire directly. | Four meaning units are **not** a four-word limit. Being able to tokenize a question is not evidence that either frozen decoder can produce it from a supported code. A short spoken-style answer, paraphrase or clarification is untested, not mathematically impossible. |

### What would count

1. **Check the current turn and its context separately.** Use one input path for every user turn in both languages. The host must not classify corrections, supply a resolved object or rewrite a fragment. Check actual encoded values and masks against the distinctions the core needs. Identical fragments should be allowed to encode identically: the previous topic is what differs. By contrast, if “And the black one?” and “And the yellow one?” collapse after the same history, a deterministic core cannot recover the missing distinction.
2. **Keep short-lived state in the conversation core.** Let it retain its own prior decisions, not evaluator-supplied history labels. This would extend the runtime, not change the language weights. Compare the live exchange against the same scene and last turn with state cleared. Check that session resets remove the previous topic. A supplied transcript is at most a comparison, not evidence of learned state tracking.
3. **Demonstrate interchange.** Compare the reader, conversation core and restored reader. Require the follow-up to track the right topic and the correction to select the new referent. Check both input and output languages using the frozen decoders, without host-written replies. Verify restoration separately from answer quality.

**Stop boundary:** If the frozen partners demonstrably erase a necessary distinction or cannot express a required answer, preserve the counterexample and stop. Do not call that a conversation pass or redesign the partners here. Carry the limitation into [MS6](milestones/ms06.md). Failure to learn alone would not establish an interface limitation. The broader [clarification proposal](record/COG-J-065.md) is outside this test.

## First proposed comparison

Start with **reading versus one reasoning operation**, not four new training programmes. Use direct evidence versus transitive comparison on identical 18B inputs. The [frozen reader check](ms5-preflight.md) stopped this comparison before fitting. For a future proposal: Specify which information must cross both boundaries, what the encoder may be taught and which conclusions only the core may learn. Reserve fresh worlds, constructions and combinations before fitting. Keep tasks absent from language education where claiming unseen-task transfer; otherwise call it reuse across known tasks.

- Hold the language weights, tokenization, interface and inference code fixed. No shared gradients, task-specific language adapters, raw text to the core, gold tags at inference or answer bypass. Swap cores explicitly and reinstall reading to verify unchanged outputs. Decode each core state twice without a second reasoning pass.
- Check the new core on supplied structure and the decoders on supplied meanings separately. Compare a direct task-specific control, simple lookup on predicted fields and a core ablation. Use cases where the requested operations disagree. If a bypass succeeds, the test has not isolated core use.
- Score generated meaning on EN→EN, EN→ES, ES→EN and ES→ES. Count both-correct, shared mistakes, decisive edits, stable correct answers after irrelevant edits, false refusals and rejects. Retain failures and all starts. Report paired changes, uncertainty by independent world or author, cost and active versus installed parameters.
- If the structured control fails, fix the task or core before blaming language. If it passes but the composed system fails, isolate input and output losses. If the second core passes only after changing a language partner, report adaptation, not interchange. A successful pair is evidence for that pair, not completion of MS5.

## Start the next session here

Preserve [MS5D](../../reports/cognition/ms5d.md) and its locked components. The 22 standalone comparison groups and both 320-group swap splits are spent. Read [COG-EXP-019E0](../../reports/cognition/ms5e0.md), the [hallucination review](../../reports/cognition/ms5e0-review.md) and [COG-EXP-019E0B](../../reports/cognition/ms5e0b.md). Both sets of 16 diagnostic location keys are retired. [COG-EXP-019E1](../../reports/cognition/ms5e1.md) passed scripted runtime and restoration checks on retired fixtures; [COG-J-056](record/COG-J-056.md) records that this is conformance, not a learned third core. E.2 is closed because its remaining keys were already present in earlier evaluation. The [post-run audit](../../reports/cognition/ms5e1-review.md) fixes malformed-answer handling and checks role rotation. The [COG-EXP-019E2L language gate](../../reports/cognition/ms5e2-language.md) failed on seven English 18002 passages after the [symbolic audit](../../reports/cognition/ms5e2-symbolic.md) passed. [COG-J-057](record/COG-J-057.md) stopped fitting. [COG-J-058](record/COG-J-058.md) found earlier-context sensitivity in two matched pairs. [COG-J-059](record/COG-J-059.md) then closed that descriptive investigation: preserve the fifth-record counterexamples, do not reorder or rename as a repair, and do not reopen the language gate. No singleton reliability or bilingual interchange claim follows.

The [W0 inventory](../../reports/cognition/ms5ew-capacity.md), [W1 CPU screen](../../reports/cognition/ms5ew1.md) and [W2 concurrent T4 screen](../../reports/cognition/ms5ew2.md) concern anonymous combinations and engineering feasibility. [COG-J-060](record/COG-J-060.md) stopped on projected cost; [COG-J-061](record/COG-J-061.md) recorded overlap and released the device. The [W3 protocol](../experiments/cognition-ms5ew3.md) is the separate authorization for an anonymous-combination preflight and training under its own cap, distinct from the closed E.2 language study. The [W3 results](../../reports/cognition/COG-EXP-019EW3-report.md) show that all three independently trained cores completed every anonymous validation group at 200,000 steps. Start 18003 failed the late stability check. All three passed [one-shot confirmation](evidence/COG-EXP-019EW3-evidence.md). The panel is spent. [COG-J-063](record/COG-J-063.md) limits this result to anonymous lookup, not bilingual interchange. A reproduction guide, contribution guide or design document explains checks and review; none grants authorization for training, allocation or unsealing.

The [bilingual handoff](record/COG-EXP-019EB1.md) passed with frozen partners and real IDs on four retired query keys. The reader returned to its previous behavior, including its mistakes. [COG-J-064](record/COG-J-064.md) retires that diagnostic panel and leaves broader qualification open.

**MS5 is closed.** [Decision 068](record/COG-J-068.md) records the scope of the interchange result. The [conversation language screen](../../reports/cognition/COG-EXP-019F0-report.md) failed before scenes or fitting. [EQ1](record/COG-EXP-019EQ1.md) remains parked before its symbolic audit. No panel has been assigned. A later three-core comparison would need fresh comparison groups. Continue with [MS6 design](milestones/ms06.md), not a retry.

Do not reopen spent panels, unseal confirmation data or resume completed allocations. Use the [contribution process](contribute.md) for a new proposal and record any new decision separately.
