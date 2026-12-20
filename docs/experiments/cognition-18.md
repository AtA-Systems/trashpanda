# 18 · Can a bilingual reader follow meaning rather than word overlap?

**Design proposal, not a run authorization or a frozen recipe.** The [MS4 goal](../roadmap/modular-cognition.md#ms4-first-useful-model--bilingual-reading-comprehension)
is ordinary English or Spanish input, evidence-based answers in either language
from one shared reasoning pass, and honest handling of insufficient evidence.
Keep [Bridge](cognition-16d.md) as the historical baseline and [17D](cognition-17d.md)
as a specialist reference. Neither is a matched control for a new interface.

| Order | Decision | If unsuccessful |
|---|---|---|
| 18A design | Can the tests defeat simple shortcuts? | Repair the test before fitting models. |
| 18B + 18A execution | Can independent modules communicate roles, polarity and senses? | Locate the failing boundary; no vocabulary sweep. |
| [18B2 (proposed)](cognition-18b2.md) | Does explicit composition improve frozen-partner passage extraction? | Separate wording from combination shifts before expansion. |
| 18B-S | Can a second core use the same language modules? | Record the MS5 risk before expanding; not a veto on a useful reader. |
| 18C | Can we increase lexical and construction coverage without losing familiar skills? | Keep the smallest supported bank; defer larger tiers. |
| 18D | Can a reader combine evidence across sentences? | Keep the demonstrated scope; no claim of natural reading. |
| 18E | Does the frozen system work for independent writers? | Report the gap; new material required after any change. |

## Shared experimental contract

- Plan three independent starts (base seeds 18001–18003) and identical world
  schedules across matched arms. Train each encoder, core and decoder separately.
  Never tune components jointly. At inference encode only ordinary raw text;
  no sense tags, gold segmentation, answer IDs, external fact tables or grammar
  lookup. One shared answer representation feeds both decoders. No re-reading,
  translation relay or additional reasoning pass when changing output language.
- Keep a maximum of 32 × 256 floating-point slots plus validity mask at each
  boundary. Publish field semantics, mask, capacity, truncation and information
  available to each module. No text bypass or label in padding. Log overflow,
  unknowns, rejection, empty and unterminated responses as end-to-end failures.
- Group by canonical world **before** rendering. Keep languages, permutations,
  edits, questions and paraphrases together. Reserve construction families and
  sense/context combinations separately. Audit semantic and surface overlap,
  accidental cues, answer priors, label noise and train coverage in both languages.
- Report EN→EN, EN→ES, ES→EN, ES→ES separately for every start, both outputs
  correct on the same pass, agreement **and** correctness, generated answer meaning,
  form and termination. For controlled tests lock acceptable realizations before
  scoring. A deterministic scorer maps whole answers to canonical meanings,
  rejecting malformed, extra or ambiguous content. Require ≥98% agreement with
  bilingual human labels on a disjoint calibration set including wrong answers;
  otherwise use blind human grading. Keep exact text separate. Never substitute slot similarity for answers.
- Equal exposure is primary. Also compare snapshots at common counted training
  work fixed before training; report preprocessing, previous training, auxiliary
  labels, active/total parameters, FLOPs, memory and elapsed time separately.
  Preserve failures. Report paired changes with 2,000 bootstrap resamples of
  whole world families (seed 18042), not independent routes or training seeds.
- Before each stage freeze splits, examples, rubrics, denominators, module seeds,
  tensor schemas, loss weights, optimizer, step caps, matched snapshots, hardware,
  recovery rules and approved budget. CPU data/contract and replay tests precede
  any GPU pilot. Choose on development only, then one locked CPU readout for all
  starts and prespecified arms on fresh examples only. No retry on final scores. No prior budget carries
  forward. Treat thresholds below as proposed engineering gates, not significance.

### Proposed resource and decision limits

Planning ceilings, **not estimates or permission to spend**. CPU-only 18A design
and 18E evaluation. At most one T4 at a time; 6 GPU-hours for 18B including 18A
fits and controls, 1 for 18B-S, 4 for 18C and 5 for 18D (16 total, including setup,
pilots, saves, recovery and release). Authorize stages separately; no automatic
transfers. Limit each fit to 5,000 updates, except the explicitly extended 18C
exposure control (10,000). One timing/replay pilot and at most two development
recipes per arm, including learned baselines. Fix the recipe grid, training FLOP
ceilings and exact exposure schedule after timing but before any development
comparison. If mandatory arms cannot fit, pause and re-plan; don't drop controls or
starts. Stop if a target can only be met by changing the test.

For lower-bound gates require each start to clear the stated target minus five
percentage points; reverse the margin for upper bounds. Report 95% intervals. For
claimed superiority require the lower bound of the paired difference to beat zero
against the best restricted control (take the maximum control score inside each
resample). Use the preregistered primary contrast; other comparisons are
descriptive. World resampling does not establish transfer to new writers.

## 18A · Design the shortcut tests first; execute against 18B

The [realization pilot](cognition-18-synthesis.md) tests generation and QA only.
The [18A contrast bank](cognition-18-bank.md) implements the synthetic panels;
human review and reader scoring remain separate.
The [public human QA bank](cognition-18-human.md) is a separate external diagnostic,
not a source of prompts, training data or independent 18E certification.

Begin with **40 hand-audited sanity pairs per input language**, eight per family,
three to five ambiguous forms per language. Include *study* and *banco*; use
natural language-specific ambiguity, not literal translations. Never select models
on the 40 examples. Generate separate development and locked confirmation panels of
64 and 128 pairs respectively **per family per input language**. Divide each
equally between bag-matched changes and broader semantic contrasts. Include
additional unchanged-answer controls, one per changed pair. Count distinct frames
and senses as well as worlds. A hundred noun substitutions are not a hundred
independent syntax tests.

| Family | Contrast | Required distinction |
|---|---|---|
| Polarity and scope | “The red cup is in the study, not the garage” vs “The red cup is in the garage, not the study” | Same words; different supported location. |
| Roles and order | “Ana handed Luis the book” vs “Luis handed Ana the book” | Identify giver and recipient; include passive voice. |
| Part of speech | “I study in the study” | Ask separately about activity and room. Contrast *book* a ticket vs read a *book*. |
| Same part of speech | “Se sentó en el banco del parque” vs “Depositó dinero en el banco” | Seat vs financial institution. Ask about use, not just translation. |
| Combined | “Ana studies in the kitchen, not the study” vs “Ana studies in the study, not the kitchen” | Preserve activity, change its location. |

**Evidence policy.** One current location per identified object within the stated
snapshot. “The red cup is in the study. The red cup is not in the garage.” supports
**study**. The negative statement alone rules out the garage but does not locate
the cup. Positive and negative assertions about the same location conflict; two
distinct positive locations conflict only under exclusivity. Repetition is not
conflict. Contradictions about unrelated objects must not change the answer. Scope
negation explicitly; not studying in a room does not imply absence from it. Exclude
genuinely ambiguous gold before sealing, with bilingual adjudication.

**Bag-matched ambiguity example.** “Ana sat on the bank beside the river. Luis
visited the bank for a loan.” Swap Ana and Luis, holding the question “What kind of
bank did Ana use?” fixed. Score riverbank vs financial institution, not the string
*bank*. Vary clause order, voice, names and cues. For part of speech, swap subjects
in “Ana will book a flight. Luis will read a book.” Ask whether *book* in Ana’s
clause means reserve or a publication. Single-sentence illustrations above are not
by themselves bag-matched evidence. Verify intended senses independently in each
language.

**Controls.** Counterbalance answers, order, distractors, location of negation and
frame cues. Include equal-token-multiset pairs with identical questions and
opposite answers, plus same-answer paraphrases and irrelevant edits. Require
questions that probe each ambiguous occurrence; counterbalance answers within each
question type. Hold back two forms per language from targeted ambiguity training
while exposing their component uses in ordinary contexts. Report these separately
from unseen strings. Do not claim general word-sense resolution.

Train question-only, unordered passage + question, and position/frame-only
baselines on identical splits. Verify identical unordered inputs on bag-matched
pairs **after tokenization**. A deterministic unordered predictor gets zero fully
correct pairs there, not 50%; report member accuracy too. For other panels derive
chance from the actual label distribution and joint scoring rule. Audit any strong
shortcut before sealing. Report negation-only and first/last-mention heuristics.

Primary: on bag-matched changes, fraction of pairs with **both** generated meanings
right. Target ≥85% macro over families per route averaged over starts, no family
below 75%, input-language gap ≤10 percentage points on aligned content. Report
same-answer stability with both correct, missing vs conflict, false refusals,
unsupported positive claims and held-out forms separately. Require advantage over
the strongest restricted baseline on the primary panel. Report results by family on
broader changes and compare held-out senses with controls separately. Require at
least 75% on broader changes per family; a POS test must require the sense, not
merely copying a verb. Do not pool language-specific ambiguity as aligned.

## 18B · Test the interface, not an answer lookup

See the [18B stream, module contracts and CPU preflight](cognition-18b.md).
This setup is separate from authorization and the final execution freeze.

First define a common graph of events, participating entities, ordered roles,
attributes, polarity and evidence scope. Reserve support now for names, time,
quantity, cause, reference and the comparative predicates older/younger and
heavier/lighter. Train on direct comparatives in both languages, not chains. Before
fitting, serialize worst-case 18D passages and queries into a **combined** 32-slot
input, with a fixed query reservation. Require lossless round trips on in-scope
gold graphs. If this fails, revise the contract before the comparison. Represent
questions without resolving the requested participant. Hide query text from the
passage encoder (independent calls with shared weights); the core receives both
descriptions. Answer with a variable sequence of entity, predicate, value or
evidence-status content units, not one of ten location sentences. Decoders learn to
express the content, not to recover it from the passage. Include names, actions and
reasons as answers. No inference-time handcrafted matches, rule resolver or
word-sense dictionary in the primary system.

1. **Feasibility:** check lossless clean serialization, permutation invariants,
   coverage and bounds for the intended tasks. Test both clean-code decoders and
   core on gold events. Test a deterministic evidence resolver on predicted events
   where readable. Log role, polarity and sense errors independently.
2. **Primary matched contrast:** fixed role positions and categorical payloads
   versus the same positions with continuous learned payloads. Use a common
   training-only concept inventory. Compare one-hot blocks vs a frozen continuous
   codebook learned only on training events; charge all codebook work to that arm. Keep the same field
   labels, answer format, capacity envelope, world schedule and core architecture;
   train independent partners for each representation. No explicit equality in
   either. Fit cores with matched event corruption calibrated on out-of-fold training
   predictions, never validation/test errors. Keep a clean-core sensitivity check.
   After fidelity review, decoders always learn the meaning supplied to them;
   do not pair corrupt answer units with gold text. See the 18B training freeze.
   Count all calibration and fitting work; report noise by field and arm.
   As a negative control, swap agent and recipient bindings at the core input
   while holding words fixed; distinguish this from reordering intact facts.
3. **Mechanism checks:** on the categorical arm separately add explicit equality
   features and remove direct sense-classification loss while retaining event
   supervision. Count indirect supervision; do not call it unsupervised. Include
   a mandatory matched text Transformer with the same auxiliary targets, data
   and encoder supervision. Match total parameters within 5%, compare equal
   exposure and equal counted FLOPs separately; a
   historical pretrained Bridge versus a fresh model cannot isolate modularity.
4. **References:** on the overlapping affirmative subset only, compare unchanged
   Bridge/17D where compatible, logging unsupported coverage. For the old frozen
   interface probe field recoverability and effective rank on development data;
   low accuracy alone cannot diagnose representational collapse.

Use 18A development results to nominate the cheapest qualifying primary arm by
counted training work, breaking ties by active parameters. Keep held-out results
for confirmation, not reselection. If the nominee fails confirmation, stop rather
than switching arms. If neither qualifies, report which of clean core, language
extraction, slot transfer and decoding failed before proposing more work.

### 18B2 · Proposed encoder investigation

See the [four-cell design](cognition-18b2.md). Its proposed additional budget
is outside the original series ceiling, not a transfer of unused hours. No
training decision is implied. Keep the original confirmation panel sealed.

### 18B-S · Small MS5 feasibility check

Freeze and hash all four language modules. On the same event descriptions swap a
retrieval core for a separately trained two-hop relationship core. Give both cores
the same direct and implied question forms; reuse the existing reading core as the
direct-retrieval control, not an asserted hard retrieval limit. Example: Ana is
older than Luis; Luis is older than Jo. Query both directly stated and implied
relations (e.g. “Who is older, Jo or Ana?”). Also test weight comparisons. Balance
premise order, inverse wording, candidate order and entity position. Include broken
chains, unrelated premises and insufficient evidence. Use 128 locked chain pairs
per relation, plus matched direct and missing-link controls. Use already
expressible names and statuses. No adapter, vocabulary update or relabeling by the
encoder. Compare direct retrieval, deterministic closure and question-only
baselines. Pair each chain with a minimal reversal changing the answer. Require
≥85% paired two-hop accuracy per route and improvement over retrieval on implied
answers. Swap back and require unchanged weights and identical reference
predictions. This is not full MS5: reasoning, knowledge and conversation cores must
later use the **final** MS4 modules.

## 18C · Expand language while holding meanings fixed

Follow [17V](cognition-17v.md): audit meaningful forms first. Compare nested 500 vs
1,000 forms per language with equal concept coverage, union tokenizer, matched
initial shared rows and answer distributions. Vary synonyms at fixed syntax first,
then construction diversity at fixed vocabulary. Construct the union tokenizer from
training lexicons only. Map new input forms to existing canonical answers. Add a
secondary exposure control: balance target form counts and give the larger bank
twice the examples to equalize per-form exposure; report actual frequencies, cost
and residual imbalance. Do not confuse this contrast with the equal-work
comparison. Freeze the chosen core and both decoders. Evaluate common, expansion,
unseen combinations and construction rewrites separately. Report unknown names and
literal spelling as a distinct transport problem, not a synonym score. Never pad
the bank to hit a number. Target ≥85% meaning on expansion per route and ≤3 pp
familiar regression. Defer 2,000–5,000 forms, broader ambiguity and new referents
pending review.

## 18D · Connected evidence

Progress from short connected passages to 3–6 sentences about schedules, messages
and everyday events. Test direct lookup, reference, before/after, reasons, and
one-step time arithmetic separately before combining. Example: normal closing at
six, Friday two hours early for repairs. Ask when, why and who is doing the repairs
(unspecified); change two to three, then change only the reason. Preserve
unaffected answers. Include unrelated conflicts and relevant missing premises. Pair
each with a same-vocabulary distractor. Compare retrieval, question-only, full
reader and gold-event ceilings. No free arithmetic solver. Separate development and
locked confirmation (128 independent world groups per skill per language on each
split). Hold out time/offset combinations, not just names; balance answer times and
vary event order independently of mention order. Include supported, unsupported,
decisive and unchanged-answer variants.

First measure frozen transfer; separately train replacement components only for
newly required coverage, with versioned contracts and distinct results. Rerun
shortcut regressions on fresh worlds. Require ≥90% paired decisive-edit accuracy
and ≥90% correct unsupported handling per route on development and on one locked
synthetic test before proceeding to natural evaluation. A schema change invalidates
earlier swap guarantees; repeat the swap check on a fresh panel before claiming
compatibility.

## 18E · Independent human test, not a template contest

Freeze model, CLI, scope and scoring instructions before collection. Brief writers
on everyday notices, messages and event descriptions, 2–6 sentences, one language
per submission, answerable from the text or explicitly missing information. No
vocabulary restrictions or examples of permissible syntax. Use topics distinct from
judge calibration. Screen only for these scope rules, consent, duplicates and
adjudicated ambiguity, never model vocabulary or fit. Target eight independent
two-writer teams per language × ten fresh situations each, not translated copies.
No training examples, model feedback or templates. Ask for ordinary passages plus
independently phrased questions, supported answers, missing information and
relevant/irrelevant edits. For every situation require a supported question on the
original and both edits, plus one unsupported question on the original. Assign a
different writer to phrase the questions; keep the same writer teams together in
resampling. Require explicit unchanged answers for irrelevant edits and different
answers for relevant edits. Independent bilingual judges check entailment,
acceptable meanings and ambiguity before sealing. Blind grade outputs. Two
independent judges must reach Cohen’s κ ≥0.80 for answerability and answer
correctness on balanced disjoint calibration before sealing; revise the rubric and
recalibrate if needed. Report live agreement, adjudicate disputes blind and publish
exclusion counts. Include all eligible submissions in the denominator, even grammar
rejections. Show a second all-submitted denominator with excluded items counted as
non-successes, where consent allows. Separate out-of-scope challenges, don't
rewrite them into accepted syntax. No writer or world overlap with development.
Report writer-level results and bootstrap teams, then situations within writer
team. No individual crosses teams. Average situations within team, then teams,
starts and routes equally. Score same-answer stability and false refusals
separately. If writers are unavailable, keep 18E pending.

**Proposed MS4 review:** ≥85% generated meaning overall, ≥80% each route, ≥90%
paired changed-evidence success and ≥90% correct unsupported handling per route,
≥95% semantic agreement between decoders on each input language (both must produce
valid answers; also report both-correct, since matching mistakes can agree).
Require switchable decoders without new reasoning or weight changes. Inspect
uncertainty, per-start failures and coverage before acceptance. No synthetic score
closes MS4 by itself.
