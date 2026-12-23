# MS6 · Can the proposed interface carry the task?

Owner: [COG-EXP-020S1](../research/record/COG-EXP-020S1.md)

**Deferred · restricted diagnostic only.** This offline audit applies only to the award schema. It neither defines the corpus nor gates the [main sequence](../research/record/COG-EXP-020S2.md#experiment-sequence). Its limits and CLI do not apply to learned interfaces.

## Data and independence

Start with short, originally English and originally Spanish public notices about awards or grants, not translated copies. This bounds events, not possible names or values. Before selecting sources, document publisher, version, provenance, license, privacy review, permitted training, editing and redistribution, and overlap with previous panels and training corpora. Reject unclear rights. Preserve hashes, attribution, exclusions and replay permissions. No web search at inference.

For this diagnostic only, audit 30 development families per language by hand, without training. Group related documents, translations, near duplicates and shared focal entities across both languages before splitting; keep whole connected groups together, including distractors and variants. Reserve confirmation publishers where feasible. Audit all auxiliary data against reserved groups. Stop on unresolved leakage or insufficient independent groups; never fill a quota with paraphrases.

## Source and rights screen · 22 December 2026

Policy pages only were reviewed. No passage has been selected, downloaded for the pilot or cleared. These are candidate terms, not blanket permission for model training.

| Candidate | Reuse basis and decision |
| --- | --- |
| UK departmental funding announcements (EN) | [GOV.UK terms](https://www.gov.uk/help/terms-conditions) say most content is under the OGL. Require explicit [OGL v3](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) coverage for the item. It allows copying, adaptation and distribution. Keep the provider’s attribution or the prescribed default with licence link. Exclude personal data, third-party quotes, marks and logos; imply no endorsement. |
| European Commission funding news (ES or EN) | [Commission notice](https://commission.europa.eu/legal-notice_en) covers EU-owned content on that site by default under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), allowing sharing and adaptation with attribution, licence link and changes identified. Check exceptions, subdomain terms and ownership; exclude third-party text, private individuals and protected branding. Require documented original composition in the target language, not a language switch or translated release. Spanish availability is unresolved. |
| Spanish official gazette, BOE (ES) | [Conditions 3–4](https://www.boe.es/informacion/aviso_legal/) permit adaptations but prohibit distorting meaning. Exclude from the pilot: changing recipients or amounts could violate that condition. Do not substitute a translation if the ES quota fails. |

Before acquisition, obtain separate approval for named sources, access method and personnel. Before inclusion, a rights reviewer must sign off on each of the three excerpts and on contributor permissions for questions, edits and annotations. Keep publisher, item URL, publication and access dates, snapshot and terms hashes, original-language evidence, licence/version and required credit. Record permission separately for copying, editing, redistribution, replay and future training. A pending training decision bars training, not an otherwise cleared S1 audit. Exclude uncertain pilot uses. Mark all changes as fictional counterfactuals in the provenance ledger and any distribution, never as publisher statements. Keep edit labels out of model inputs. Use organizational recipients only.

## One family, one natural question

Have a native speaker ask a question about an unedited passage. Supply three passages in random order, including plausible same-topic alternatives. Hold the question fixed across four cases:

| Case | Example: Who received the grant? | Required behavior |
| --- | --- | --- |
| Original | Agency A awarded B the grant. | Cite support and answer B. |
| Changed | Agency A awarded C the grant. | Change to C. |
| Paraphrase | B received the grant from A. | Keep B. |
| Unsupported | B and C applied; neither is identified as winner. | Cite nothing and abstain. |

The illustration is not data. Balance names, dates and quantities. Rotate role reversals, negation, cross-sentence reference and high-overlap distractors. Keep candidate mentions in unsupported sets; include one naturally unsupported question per development and confirmation family as a separate check against edit cues. Also vary the requested role with passages fixed. Two independent speakers label answerability, minimal supporting sentences, query, facts and acceptable answers; adjudicate disagreements before scoring. Report agreement, exclusions and unedited versus edited results separately.

## Interface audit

Encode each passage without its question, and the question without passages. Propose event records with predicate, roles, polarity, linked local mentions, typed values and sentence provenance; queries specify constraints and a requested slot. Bind matching mentions across records through local IDs assigned by the reader, not gold entity annotations. Preserve unseen names as UTF-8 spans and dates and quantities as normalized typed values; test round trips for all three. No support flag, ranked answer, original text or hidden state goes to the core. It returns evidence IDs and a value pointer or abstains. Only the selected value reaches the [writer](COG-EXP-020S3-protocol.md). Count all payload tables in interface cost.

Hand-encode the pilot, serialize and round-trip the records, then have a blinded adjudicator solve from records alone. Check every required distinction, including differing questions. Compare **all** core-visible fields for identical inputs requiring incompatible core outputs, not just differing final strings for the same valid pointer. Also randomize local IDs and order to uncover accidental cues. Stop on any unrepresentable case, unresolved disagreement or conflicting collision; record exclusions rather than narrowing the task after inspection. Passing permits proposing learned tests, not a claim of comprehension.

## Pilot procedure and resource boundary

- Stop at 30 development families per language: 10 each targeting an organization, calendar date or currency amount. Include at least five examples each of negation, role reversal and cross-sentence reference per language (overlap allowed). Use one independent document/entity group per family. For each family add a naturally unsupported question and a different answerable role question on the original passages. This gives 360 cases; replay each once with permuted IDs and order. No training or sealed examples.
- Before coding, record the sampling order, excluded candidates and reasons. Compare document hashes, normalized text, near matches and entity aliases across languages and prior inventories; manually resolve suspected links. Keep independent labels and exact pre-adjudication agreement counts per field and language. A third reviewer adjudicates. Freeze the unique minimal citation set and pointer, or stop if ambiguity remains. Log unencodable cases as failures, not replacements.
- Store one signed review record per family covering source checks, grouping, independent labels, adjudication, span offsets, normalized values, and the checks above. Its `review` digest binds the panel to that record. A second custodian must verify hashes and substantive approvals manually; the CLI checks digest format and uniqueness only. Never publish restricted text or identities in the receipt.
- Before a run, name the investigator and independent blind solver, approve staffing (maximum 120 person-hours total), lock the panel and tool revision, and record Python version and CPU model. Limit to one offline CPU host, 2 GiB RAM and 10 CPU minutes per CLI invocation, no GPU or external service. Enforce caps externally. Stop at exhaustion, missing approvals or insufficient coverage; no top-ups. Resume interrupted work only from identical hashed inputs with remaining budget and a recorded reason.

## Machine contract and replay

Proposed CLI contract only; the runner and tests are outside this plan. Require Python 3.11+, the standard library and an invented test family that never enters the pilot. Use private immutable paths outside source control. Proposed invocations after implementation review and authorization:

```sh
python scripts/ms6_s1_audit.py panel.json --blind blind.json
python scripts/ms6_s1_audit.py panel.json --answers answers.json
```

`panel.json` is a UTF-8 array. Each entry has unique `id`, `language` (`EN` or `ES`), `review` (lowercase SHA-256 of the signed record), and `cases` keyed by `original`, `changed`, `paraphrase`, `unsupported`, `negative`, `role` in the sense above. Each case contains:

| Field | Contract |
| --- | --- |
| `values` | Local array of `{type, text, unit}`. Exact UTF-8 name or ISO date with null unit, or nonnegative decimal string with two places and EUR, GBP or USD. Repeated mentions of the same referent use one index. No answer-ranked IDs. |
| `events` | Array of `{predicate, positive, passage, sentence, roles}`. Predicate `award` or `apply`, Boolean polarity, zero-based passage and sentence, and a nonempty map from `giver`, `recipient`, `date` or `quantity` to local value indices. Use explicit linked events for cross-sentence support. |
| `query` | `{predicate, slot, constraints}` for `award`; slot is a requested role, constraints a nonempty map of other roles to indices. Hold the query and its referenced values fixed across the four contrasts. Hold original events and table fixed for both extra questions. |
| `gold` | `null` for abstention, otherwise `{pointer, support}` with value index and sorted unique list of `[passage, sentence]` citations. A human verifies grounding, including polarity, constraints, and that all cited premises are necessary. |

The export strips everything except query, events and the ordered value types. One deterministic perturbation per case (Python `Random(11)` in panel order) relabels passage and value IDs and shuffles events; remap gold consistently. Check canonical JSON bytes against all other visible records, then order by wire digest. This tests exact collisions in the submitted and sampled representations, not every possible permutation. Never infer absence of information loss from this check alone.

Give the blind solver only the exported array, its SHA-256 and the wire specification. Return a JSON object with `blind_sha256` and `answers`, one gold-shaped decision per row, in order. Archive both command receipts plus panel, solver response and tool hashes. Exit 2 means invalid input or audit preparation failure; exit 1 means a scored disagreement; exit 0 on export alone is **not** a pass.

**Decision:** Require all manual checks, exact payload recovery against the reviewed source spans/normalized values, zero conflicting collisions and 720/720 correct blind decisions. Report errors by language, case and permutation, including zero-count cells, and record exclusions and resource use. Any miss stops this diagnostic for diagnosis. Neither outcome qualifies or disqualifies the learned interfaces. Preserve failures and replay receipts under the publication workflow.
