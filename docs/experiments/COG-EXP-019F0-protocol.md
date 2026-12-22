# MS5F.0 · Can the frozen interface carry a short conversation?

Owner: [COG-EXP-019F0](../research/record/COG-EXP-019F0.md)

**F.0a · isolated language screen only. F.0b and F.1 remain proposals.** [Decision 066](../research/record/COG-J-066.md) asks for contextual follow-ups and changes of intent, not open dialogue. F.0 tests necessary interface conditions, not a learned conversation core. Nothing here selects a panel, approves execution or reopens a spent test.

## What reaches the core

Use every matched start (18001–18003), the selected B.2B English and Spanish encoders, generation-22 categorical codec, tokenizer and both frozen decoders as in [EB1](../research/record/COG-EXP-019EB1.md). Verify component identities, not just sizes. The scene is fixed within an exchange and supplied in the input language. Each user utterance takes the same question path, including corrections. No transcript, tool state, language tag, act label, turn number, target, raw tokens or history annotation reaches the core.

Use [the scalar binding](../../scripts/ms5e1_endpoint.py) through `inputs` and `encode`, not tool dispatch. [`predict_fields`](../../scripts/s18b_system.py) encodes the scene and utterance independently; compare [`Codec.events`](../../scripts/s18b_schema.py) values **and** validity masks after canonicalization. A nonempty color under an erased predicate does not survive. Record raw argmax IDs separately to locate losses. Never read logits, invalid slots or padding as extra meaning.

The proposed reference for a location turn is the existing `at` query with exactly the overt theme and/or color, every other field empty. Missing information stays empty until the core resolves it. This is a **new expectation** on partial utterances, not a claim that 18B trained on fragments. Use supplied records only for comparison; never patch the live wire.

## A four-turn diagnostic

Use only retired [E.0b](../../reports/cognition/ms5e0b.md) vocabulary. The proposed pair is notebook/blanket (libreta/manta), in black/yellow (negra/amarilla). Both nouns are feminine: the article in a Spanish color fragment cannot reveal the missing topic. These are familiar keys, never fresh qualification material.

| User turn | English | Spanish | Intended key after the turn |
| --- | --- | --- | --- |
| 1 | Where is the black notebook? | ¿Dónde está la libreta negra? | black notebook |
| 2 | And the yellow one? | ¿Y la amarilla? | yellow notebook |
| 3 | Sorry, I meant the blanket. | Perdón, quería decir la manta. | yellow blanket |
| 4 | And the black one? | ¿Y la negra? | black blanket |

Each answer is the corresponding room in the fixed scene. Only the example's initial turn specifies both fields. A full correction would let an ordinary reader answer turn 3 and a cache of the last full request answer turn 4. Here neither is sufficient.

**Bounded convention:** an omitted field means “keep the last value of that field.” A correction changes the intended item, not the facts. This is one stipulated reading of potentially ambiguous fragments, not a claim about every speaker's intent. Plain and repair forms have the same update rule; success cannot show that the core understands apologies.

### Cross the choices, not just the wording

- Start at each of the four keys. Use the first question frame in [LOCATION](../../scripts/s18_frames.py) with [`_item`](../../scripts/s18b_data.py).
- For each of the next three turns independently choose **C** (supply color) or **O** (supply object), then either of that field's two values. Include repeats as deliberate controls, even when a repeated correction sounds odd. All eight schedules matter: e.g. CCC requires retaining the opening object through the last color turn, whereas COC requires using the **updated** object at the end.
- Plain C: “And the {color} one?” / “¿Y la {color}?”; plain O: “And the {object}?” / “¿Y la {object}?”. Turn 3 alone also has a repair twin: “Sorry, I meant the {color} one.” or “Sorry, I meant the {object}.” / “Perdón, quería decir la {color}.” or “Perdón, quería decir la {object}.” Use the literal bank forms with no synonyms or alternatives.
- This gives **4 × 4³ × 2 = 512 paths per scene**, but just **12 distinct user strings per language**: four openers, four plain fragments and four repair fragments. Count repeated prefixes once when measuring distinguishability. Paths, translations and decoders are paired controls, not independent samples.

## F.0a · First check the words and answers

This screen is intentionally smaller than the conversation matrix. No scene or trained cognitive forward is needed. Use the question-only branch of `encode` with blank fact slots. Compare the 12 utterances with their canonical overt-field records per start and language. Inspect all fields, masks, missing and invented values. Test all eight existing room codes through `Codec.answers` and `terminal` against the bank's bilingual token arrays through EOS, requiring valid termination and padding. Use `[meaning_id, END, 0, 0, 0]` as the supplied answer and `encode_text(tok, text, output=True)[1:]` as the scalar decoder target (no BOS). Include the existing missing status for the later reset control. Do not score paraphrases or search for substitute codes.

Report separately per cell: 4/4 full, 4/4 plain, 4/4 repair and 9/9 supplied outputs required. Require exact values and masks across paired input languages with the same codec for the event wires. Check all six cells once, not just the best start. Report two decisions:

- **Plain follow-ups:** require all full, plain and supplied-output checks in every cell.
- **Complete scope:** additionally require all repair checks in every cell. A repair-only failure leaves the plain verdict intact but **ends this proposal before F.0b or fitting**. Changes of intent are part of [the agreed scope](../research/record/COG-J-066.md). Do not quietly drop that half of the question or claim that a wording failure disproves state tracking. No partial pass advances.

Distinguish:

1. **Information lost:** two possible utterances after the same history give identical canonical wires but require different rooms. Supply the actual conflicting pair. In F.0a compare the question-only wires with blank facts. The same fixed scene cannot supply a missing current choice under independent question encoding; F.0b checks actual composition if reached. Identical plain/repair meanings are not a collision of this kind.
2. **Contract mismatch:** e.g. the color survives but an unspoken noun appears. A different core might exploit this pattern. It fails the clean interface criterion, not an impossibility proof.
3. **Output or engineering failure:** preserve the wrong decoding, failed input check or incomplete trace; do not attribute it to memory.

## F.0b · Check the scene and the need for state

Only after F.0a passes and separate approval. Use one positive `at` statement per key (polarity `+`), in the first [location frame](../../scripts/s18_frames.py), joined by single spaces. Four positives are a new scene shape, not assumed reliable. Use four distinct rooms. Before inference enumerate room quartets in bank order; take the first whose six pairs are legal for all four keys under [BLOCKED](../../scripts/ms5e1_inventory.py), or stop if none. Do not pick by model performance. Cross all 24 room assignments with the four cyclic rotations of object-major, color-minor key order above: **96 scenes**. Every key occurs in every position and room. Report historical overlaps; make no novelty claim.

For each scene and each of the 12 strings, check the actual combined wire, including ordered facts, blank records and query, against the supplied reference and F.0a query. Require 1,152/1,152 per start and input language. Use the complete wire table to evaluate the following design checks symbolically, not as learned performance:

- **Same present, different past:** at each follow-up flip only the most recent mention of the omitted field, including the opener if needed. Hold the scene, order, other choices and current text fixed. Require identical current wires but different reference rooms. A deterministic current-turn reader can get at most one of each pair right.
- **Same past, different present:** flip the current value only. Require distinct wires and different rooms. Group by the entire observed wire prefix from reset; no identical prefix may require two different answers. Never include the target in the grouping key.
- **Change of intent:** in COC and OCO, change the middle value with the same final fragment. Require both the middle and final answers to follow that change. Plain versus repair wording alone must leave the answers unchanged.
- **Grounding:** permuting room assignments must move answers with the key. Fact rotations alone must preserve them. Check a reference that carries the last object and color against direct table targets, and require counterexamples to ignoring history, caching only the opener, always toggling, retaining only the previous fragment and ignoring the middle update. The reference and shortcuts are evaluator-only.

Require every applicable check in every cell. Report complete-path and matched-pair counts, not pooled token accuracy. A scene failure after clean fragments is a separate scene-extraction limit. No pruning to passing scenes or languages.

## Conditional F.1 · What would demonstrate a swap?

This is a design constraint for a later, separately frozen study, **not** permission to train if F.0 passes.

1. Install reader → independently trained conversation core → identical reader, one at a time. Freeze both language partners throughout. Declare the runtime change: one opaque, per-session state initialized identically at reset. Only the core sees and updates it, from the current wire and its previous state. No host slot filling, parsed act routing, transcript rewriting, teacher-forced answers, hard-coded carry rule or decoder templates. Compare with the symbolic carry rule as a baseline, not as the learned implementation.
2. Propose three matched starts. Train the core on separate supplied meaning sequences with room-answer supervision only, varying lengths, field order, stays and resets. Exclude diagnostic and protected keys and hold out whole evaluation scenes and dialogue families before fitting. Distinguish language-independent training from an English-only live-input study: success on supplied meanings is **not** English-to-Spanish zero-shot training evidence. Check capacity for these exclusions first.
3. Test complete live paths, both input languages independently and both outputs, against supplied-wire controls. Require correct changes on matched histories, no rescue of wrong intermediate turns and exact original reader traces after restoration, including errors. Keep reader accuracy separate. With state forcibly cleared, identical-current pairs must lose their joint success; if they do not, inspect for leakage. With no prior topic a fragment must yield the missing status. After each of two unrelated histories, reset and compare the same new exchange with its isolated replay.
4. Keep the retired F.0 matrix as a diagnostic only. Before fitting, define independent held-out groups, thresholds per start and route, architecture, optimization, selection, stability, compute and failure rules. If independent capacity is unavailable, do not claim qualification on recycled paths.

The strongest intended claim is reversible, bilingual, short-lived reference tracking under the stated update convention. No claim of clarification generation, factual revision, free conversation, long-term memory, generalization to new language or a particular internal representation follows.

## Before execution

Design review only. Before a run, separately approve the precise inputs and room restrictions, verify historical exposure and protected reservations, pin the source, tokenizer, weights and fixture hashes, and freeze a one-shot runner, reducer and CPU time/thread cap. Use scalar FP32 evaluation mode, no sampling or gradients. Before freezing the run, check [text encoding](../../scripts/s18b_prepare.py) for reversible normalized tokens and limits for every proposed string. Report any unencodable string separately from model errors, grouped by plain versus repair. Stop on a failed preflight without substituting words. Preserve every attempt, including invalid outputs, with hardware, timing, per-start traces, token arrays, masks, full wire hashes and replay instructions. No retries, replacement starts, threshold changes, post-hoc phrase selection or migration to a different language partner.

**Execution boundary, 22 December 2026:** one authorized local F.0a collection only, two CPU threads and 300 seconds maximum, including checkpoint loading and trace capture. Use deterministic FP32, matched starts 18001–18003, no sampling. Before collection verify normalized token round trips, pin the fixture, source and partner identities and seal the plan. The diagnostic uses only the retired vocabulary above and published answer meanings; there are no scene, room-pair or panel assignments. Exhaustively compare distinct full openers with each other and distinct update meanings within each plain or repair set for canonical collisions; give a common prior key witnessing different required referents. Score both output languages once per supplied meaning per start. Preserve any partial result and stop on timeout. No second collection, fitting, GPU allocation or confirmation is authorized. An interface pass would only justify proposing the next check.
