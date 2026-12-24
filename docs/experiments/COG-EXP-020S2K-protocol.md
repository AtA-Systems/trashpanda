# MS6 · One citation application, two independently trained readers

Owner: [COG-EXP-020S2K](../research/record/COG-EXP-020S2K.md)

**Proposed · design only · 24 December 2026.** [Scope and rationale](../research/record/COG-J-100.md). No inputs selected, models run or results claimed for this study. Implementation, data freeze and execution require approval.

## Question and use case

Can someone change one component identifier in a Trashpanda application and still get useful, source-linked short answers to unfamiliar questions about English prose? The component is the **whole pretrained reader**, including its tokenizer, native scoring, span selection and adapter. The two readers were trained independently of each other. They need not have compatible hidden states or have been trained on disjoint corpora.

Use one supplied passage per request, with no search. A user asks a question about a public notice or report and gets a short quotation linked to its source, or a notice that the reader returned no answer. The consumer verifies where the quote came from. **It does not verify that the quote answers the question.**

## What gets swapped

| Component ID | Frozen reader and adapter behavior | Practical limitation to expose |
| --- | --- | --- |
| `minilm` | [MiniLM inputs, key mini](../../reports/cognition/COG-EXP-020S2D-inputs.json), [S2D decoder](COG-EXP-020S2D-protocol.md). Encode question and passage together; best context span up to 30 tokens, earliest ties; return no answer when the native null score equals or beats it. | Reprocesses the passage per question; can decline even on supported questions. |
| `densephrases` | [DensePhrases inputs](../../reports/cognition/COG-EXP-020S2I-inputs.json), [S2I decoder](COG-EXP-020S2I-protocol.md). Encode the passage once, reuse it for subsequent questions. Score start/end independently and return the best span up to ten tokens, earliest ties. | This configuration always offers a span. No calibrated rejection mechanism. |

Use the existing pins and native choices, not a common score cutoff. Do not add an external verifier, translation, fallback reader or model-specific correction to the consumer. No new model training. DensePhrases' three matched encoders stay inside its adapter. MiniLM is not required to cache independent passage states.

## Shared Trashpanda boundary

Propose a small, additive task-level `ExtractiveReader` interface under `trashpanda.cognition`. The only inference call is `answer(passage: str, question: str) -> Quote | NoAnswer`. A read-only capability flag `supports_no_answer` is true for this MiniLM adapter and false for this DensePhrases adapter. Show the declaration at configuration time, not as a prediction of reliability. Reject `NoAnswer` from a component declaring no such support. A `Quote` contains the original `text` and half-open `start, end` Unicode code-point offsets in the exact passage. A `NoAnswer` has no text or offsets. Exceptions and malformed outputs are errors, never abstentions. Private model scores may be logged separately, never compared as probabilities. This is not the existing `Encoder` or `Decoder` tensor interface; do not change `Slots`, anchors or the recurrent runtime.

1. Resolve the configured ID to a reader once outside the consumer. Hand the same ordered requests to the same consumer in both configurations. Source ID, source URL and passage digest belong to the caller; neither gold answers nor case categories reach the reader.
2. The consumer validates `0 <= start < end <= len(passage)` and `passage[start:end] == text`, checks that text is not blank, then emits the exact quote and a citation containing source ID, URL, digest and range. On `NoAnswer`, show “No answer returned”, not “the document contains no answer”. It may not search for a better span, normalize the answer, or branch on reader identity.
3. Before real scoring, test with a fake reader: a repeated phrase where the second occurrence is selected, non-ASCII characters before it, a valid no-answer, an out-of-range span, mismatched text and a raised error. Require rejection of invalid results. Confirm a valid but deliberately irrelevant quote passes structural validation and fails answer scoring. This distinguishes integration from semantic correctness.
4. Keep separate model factories and dependencies behind the interface. Record the consumer source digest, common settings, ordered request digest, model pins and actual loaded reader ID. The sole application configuration change is the ID. Separate processes are permitted. Replay each saved result through the same consumer without loading a model and compare emitted citations and statuses exactly.

## Small paired panel

Use **six pairs of real English passages**, 12 documents, 48 requests per reader. For example, two launch announcements might both support “On what date did the launch take place?” but with different dates. A second question might ask which vehicle launched. This example is illustrative, not a benchmark item.

- Select six pairs from at least three publishers or topics. Use openly reusable passages of roughly 80–200 words, with source URL, publication date, provenance, use basis, excerpt boundaries and digest. Prefer documents first published after both pinned checkpoints were available. Exclude earlier Trashpanda examples, near-duplicates and repeated target entities across pairs. No access to sealed qualification material. “Unfamiliar” means held out from local development; public pretraining overlap cannot be ruled out.
- Each pair shares one **identically worded question** with different, explicit, short answers. Cover two pairs each of names, dates and quantities. Include a plausible competing value of the same kind in each passage. Choose facts uniquely answerable from the excerpt. A text-only audit checks that the answer is not supplied in the question.
- For each passage also ask a **second direct question** with a different answer, a **paraphrase** of the shared question, and a **plausible unsupported question** about a missing fact. These four requests test passage changes, question changes, wording sensitivity and behavior when unsupported. Do not invent or edit the source facts. Keep at least one case with non-ASCII text before an answer.
- Use a separate throwaway fixture for development. Before any scored inference, have a second reviewer check support, ambiguity, answer spans and unsupported cases without model outputs. Record disagreements and resolve or replace items before freezing. Confirm complete inputs fit both tokenizers without truncation; record model-specific span-length limits rather than silently removing difficult answers. Freeze the full panel, admissible exact source ranges, questions, order and hashes. Do not select on model output. If the panel cannot be assembled, stop and document the shortfall.

## What would count as evidence?

**Integration:** Report whether the ID-only change worked, all 48 requests per reader reached the same consumer, every response obeyed the contract, and replay matched. Any required consumer edit, hidden fallback, mismatched source, malformed range, runtime failure or dropped request is an integration defect. Preserve the failure; do not patch around it during scoring.

**Useful handoff:** For each reader separately, show the cases in which the application delivers a correct cited answer. Report all six paired traces side by side. Does changing only the passage change the quote to the right new fact? Does changing the question on the same passage do so? A correct citation must point to the supplied document and match one of the frozen ranges. The readers need not succeed on the same cases. Different strengths are a result, not a swap failure. If either reader never delivers a correct answer, report that the wiring worked but that useful operation with two components was not demonstrated. Do not extrapolate from individual successes to reliability.

**Capability profile, not a universal pass mark:** Report for each reader direct answers correct out of 24, paraphrases correct out of 12, both wordings correct, unsupported quotes versus no-answers out of 12, erroneous refusals on supported requests, and errors by answer kind. Describe representative limitations from the paired traces, separating model errors from integration defects. Keep paraphrases as a low-cost way to show users when wording matters, not a requirement for interchange. No universal accuracy threshold, winner selection or penalty for lacking an optional capability. A quotation is not evidence of general language understanding.

## Cost, stop and scope

Proposed run: local CPU only, two Torch threads, offline pinned weights, one model resident at a time, batch one, deterministic evaluation, no sampling. Use the same request order grouped by document and the same hardware. Run each reader once, record cold load, first and subsequent question times, peak process memory, weight bytes and cache bytes, including any DensePhrases passage reuse. Any caching is private to the adapter. Retain at most one passage keyed by exact text and replace it on a text change. Test an A → B → A sequence on fixtures for stale citations; the consumer has no cache lifecycle responsibilities. These are descriptive costs, not a speed benchmark. Allow 30 minutes total wall time from first load through release, including interruptions. Stop on safety, digest, budget or resource failure. Preserve completed rows and the reason for any stop. Never silently retry, retune or replace a reader after seeing the answers.

Retain a reproducible request manifest, answer key, per-request responses, component and consumer identities, replay checks and two use-case summaries. Publish only material permitted for redistribution. Record hardware, versions, elapsed time, exclusions and deviations. This experiment addresses whole-reader composition in English. It neither revises [MS6](../research/milestones/ms06.md) nor claims its bilingual routes, independent latent encoders, trained core, general reasoning or separate answer generation have been demonstrated.
