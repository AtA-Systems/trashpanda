# Modular cognition: independent scaling and bilingual reading

[Roadmap](README.md) · [Historical experiment sequence](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Roadmap)

This planning decision sets the direction for MS3 and proposes a follow-up for MS4. It does not change earlier results, freeze an experiment protocol or authorize a run.

## Starting point

[MS1](https://github.com/AtA-Systems/trashpanda/wiki/COG-MS-001-Results) delivered a working modular prototype. [MS2](https://github.com/AtA-Systems/trashpanda/wiki/COG-MS-002-Results) demonstrated a shared core with separately trained English and Spanish components and successful individual replacements. That demonstration used controlled wording. It did not establish reliable first-attempt replacement or natural-language comprehension.

## MS3: resize components, then build one useful model

**First, measure independent scaling (Experiment 16).** Starting from the integrated MS2 design, change the internal capacity of the reasoning core, an encoder or a decoder, one at a time. Keep the interface and all other component weights fixed. Train the changed component, not its partners. Compare smaller and larger replacements with a fresh same-size replacement so that ordinary refit variation is visible. Report any need for partner retraining as a limitation, not an independent replacement success.

Measure task quality, compatibility, training work and data, inference latency, throughput and memory. Distinguish equal training exposure from equal compute. Use those measurements to choose practical component sizes, not to assume that larger is better. [13C](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-013C) changed core capacity behind fixed structured endpoints; [13C2](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-013C2) changed interface width. Neither measured the full integrated bilingual trade-off.

**Then build a bounded bilingual reading-comprehension model.** A person supplies a passage and asks a question in ordinary English or Spanish without having to learn a template. One shared reasoning core answers from the passage or indicates that the passage does not give enough information. The installed decoder determines the answer language, not the input language.

| Input encoder | Shared component | English decoder | Spanish decoder |
| --- | --- | --- | --- |
| English | Same reading core | English answer | Spanish answer |
| Spanish | Same reading core | English answer | Spanish answer |

For example, given “The library normally closes at six. On Friday it will close two hours early for repairs,” ask “Why is the library closing early on Friday?” The English decoder should produce an answer such as “For repairs”; the Spanish decoder, “Por reparaciones.” Asked who is doing the repairs, either should say the passage does not specify. Changing decoders should not require a new reasoning pass.

Demonstrate usefulness on unseen, naturally written passages and independently phrased questions. Check that answers follow changed evidence, that unsupported questions are handled honestly, and that meaning survives decoder changes. Report each direction separately. A controlled-template score alone cannot establish this milestone.

The priority is independent scaling followed by reading comprehension. Adding French, exhaustive partner combinations and optimizing a fixed total parameter split are not prerequisites. Keep the historical questions open rather than treating deferral as a result.

## MS4 proposal: exchange reasoning cores

Retain the MS3 English and Spanish encoders and decoders. Train three additional cores independently: general reasoning, general knowledge and conversation. Install one core at a time and test whether it can use the existing language components without retraining them. Preserve the reading core as the reference. Automatic routing and simultaneous use of multiple cores are separate questions.

For MS3, document the interface and keep task-specific answer choices out of the language-component contract. Compatibility with future cores is a hypothesis for MS4, not a claim about the reading model.
