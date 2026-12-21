# Antigravity reviews of language acquisition

**21 December 2026 · Advisory AI responses, not experimental results.** These three responses are preserved in order, including changes of mind and disputed inferences. See [our interpretation and corrections](language-acquisition.md#where-we-disagree-with-antigravity) and the [18Z report](../../reports/cognition/18z.md). In particular, the second review mislabels the passage score as end-to-end. No numerical trigger below was adopted.

## 1. Interpreting encoder capacity after 18Z

### Which number to track

Track **Selected UH paired exact passage facts** (averaged over EN/ES, five families, three starts): **32.34% (S) to 37.76% (W) and 38.07% (D)**—roughly **32% to 38%**, not 42%. A "42" figure cherry-picks one subset (W's English 41.25% or Activity 42.45%), breaking the locked multilingual rule; D's 46.77% English hides a **0.00 pp** Spanish gain.

Do not compare 38% directly to other studies' **85%** paired-answer threshold, since exact unordered fact extraction is stricter. The closer metric is **both answer languages correct** (**51.35% to 58.75% W, 59.95% D**), still far below 85%. Because oracle facts raise UH core correctness to **88.5–92.3%** (93.39% with oracle queries; 53.1–60.9% with oracle queries alone), fact extraction is genuinely the bottleneck.

### Independent verdict: Evidence vs. conjecture

**Verdict:** Evidence does **not** favor the "below a minimum parameter count" hunch. A **data and lexical-coverage bottleneck** (no pretraining, 35 training wording triples per task) explains the results far better than a parameter threshold.

**Evidence:**
- Quadrupling capacity (0.48M to ~1.98M) yields a modest reliable gain for W (**+5.42 pp** [1.82, 9.11], passing utility), an inconsistent gain for D (**+5.73 pp**, zero in Spanish, failing utility), and an unresolved D−W contrast (+0.31 pp).
- At equal counted FLOPs, S (32.14%) beats W (23.65%) and D (28.02%).
- Familiar-held accuracy is **98.5–99.0%** across all shapes, whereas unfamiliar-supported collapses to **32.7–37.9%**—matching UH (32.3–38.1%).
- Failures cluster in **Part of speech** (1.6–14.1%) and **Word sense** (7.6–11.5%, where D drops), while UH location already hits 71–77%.

**Conjecture:** Both a minimum parameter floor for useful reading and an upper ceiling where capacity shifts to "auxiliary reasoning."

### Critique of both bounds

- **Lower bound:** Weakly supported. S already handles held relations on familiar wording (98.5%) and scores 71.4% on UH location; it is not below a floor for syntax-to-fact mapping. Without pretraining and with 35 wording triples per task, unseen vocabulary and constructions (word sense, POS) are largely unidentifiable from training data. Extra parameters may aid structural interpolation (+5.4 pp), but cannot invent unseen lexical meanings. Diminishing returns and optimization instability (D's EN/ES split, equal-FLOPs reversal) also fit better than sitting just below a phase transition.
- **Upper bound ("auxiliary reasoning"):** Unbacked by 18Z, which tests only 0.48M and ~2M with no text bypass and a frozen core. On 35 repeated templates, excess encoder capacity is far likelier to memorize phrasing and overfit (D drops from 38.07% at selection to 36.72% at stop) than to learn auxiliary reasoning.

### Distinguishing observations

- **Parameter floor vs. data ceiling:** Scaling parameters further on the same 35 triples would produce a steep, cross-lingual UH jump (including Word sense and POS) only under a parameter floor; flat curves confirm a data ceiling. Conversely, widening training wording diversity at S's size would sharply lift UH if data is limiting, whereas a true capacity floor would trap S near ~32%.
- **Auxiliary reasoning vs. overfitting:** Auxiliary reasoning would lift paired answer correctness faster than exact fact extraction (or improve held relations without wording gains); overfitting keeps familiar accuracy near 100% while unfamiliar scores stall or fall from selected to stop.

## 2. After counting training vocabulary

### Diagnosis
18Z localizes the bottleneck to the reader: oracle facts yield ~92% paired UH vs. ~38% end-to-end. Scratch training on ~600 forms and 35 frames creates two distinct failures: **ungrounded OOV words** (eval adds 214 EN / 166 ES forms, including closed-class `'no'`) and **construction overfitting** (errors with all words seen, especially POS and word-sense).

### Prioritized Next Steps & Smallest Informative Comparison
1. **Build a fresh stratified diagnostic panel** (disjoint from spent panels and new generators; designed from linguistic categories, not old test strings) crossing Seen/Unseen Lexicon (split content vs. function words) × Seen/Unseen Construction (**SL-UC**, **UL-SC**, **UL-UC**, Familiar). Score existing 18Z checkpoints first to decompose the gap at zero training cost.
2. **Run a minimal 2×2 screen at fixed S** (frozen core/decoder, 3 seeds/language, fixed 240k examples, matched plateau rule):
   - **A0:** 35 frames, ~600 forms, current 768 BPE.
   - **A1 (+Lexicon):** 35 frames, 4–6× more lemmas, inflections, and function words.
   - **A2 (+Constructions):** ~600 forms, 4–6× more syntactic frames/clause patterns.
   - **A3 (Both):** Combined A1 and A2.
3. **Separating confounds:**
   - *Lexicon vs. constructions:* Compare `A1−A0`, `A2−A0`, and `A3` across SL-UC vs. UL-SC.
   - *Exposure:* Hold total examples and updates constant; also check matched per-form/per-frame exposure curves so broader data isn't penalized by fewer repeats.
   - *Tokenization:* Keep 768 BPE fixed in A0–A3; test one tokenizer swap (larger lexicon-fitted BPE or byte-level) on the winning arm only, logging tokens/word and byte-fallback.

### Decision Logic
- **A2 >> A1 on SL-UC:** Constructions dominate; expand syntax further, then re-test W if S underfits.
- **UL-SC stays near floor in A1/A3:** Scratch readers cannot ground novel lexemes; **trigger natural-text pretraining**.
- **A3 gains ≥15pp but familiar accuracy dips or plateaus early:** Promote W (not D yet, given D’s 0pp ES gain).
- **A3 gains <5pp:** Synthetic expansion is saturating; pivot to natural text.

### Pretraining, Natural Text, or Scaling Now?
- **No model scaling now:** 4× parameters gave +5.4pp; fix linguistic coverage first.
- **Defer natural text/pretraining one cycle** to isolate synthetic headroom cleanly, **then add it**—85% paired UH on unseen words almost certainly requires distributional priors (natural-text MLM or small pretrained encoders).

### Uncertainties & Practical Risks
- **OOV ceiling:** Arbitrary unseen words (especially function/word-sense items) are unsolvable from scratch unless context/morphology forces meaning.
- **Exposure dilution:** 5× diversity at fixed 240k examples cuts repeats per item, risking premature plateaus.
- **ES morphology × BPE:** Richer Spanish inflection worsens tiny-BPE fragmentation (cf. D’s EN/ES split).
- **85% paired headroom:** Paired exactness compounds reader errors near the ~92% oracle-fact ceiling.
- **Synthetic bias:** Shared generator regularities can overstate general reading progress.

## 3. Natural text versus simulated grounding

**Challenging both views**
- *Natural corpus / word list first:* A word list lacks syntax and context, so it cannot fix 18Z’s POS (1.6–14.1%) or word-sense (7.6–11.5%) collapse. A natural corpus gives distributional priors for unseen forms, yet text co-occurrence conflates antonyms and negation and cannot bind words to the frozen 118-ID contract. Also, 18Z’s all-known failures prove unseen vocabulary is not the sole bottleneck.
- *Simulated situations first:* Teaching scalar/negative contrasts (“ajar” vs “not completely closed”) over simulated scenes risks baking a closed micro-ontology into the encoder. Lemmas absent from the simulator stay opaque byte-BPE strings, and resolving set constraints inside the reader leaks world-state reasoning into parsing.
- *Their convergence (“educate language before tasks”)* is directionally right—oracle facts lift core accuracy to 88.5–92.3% (vs 53.1–60.9% oracle queries), confirming reading is the bottleneck—but each approach addresses a different failure mode.

**Revising the earlier recommendation**
I **partially revise** deferring natural corpus at fixed 479k (`S`). Scaling 4× (`S→W`) added only +5.42 pp on paired graph (32.34→37.76%), leaving ~62% unsolved; paired answer (51.35–59.95%) hides missing facts via partial-graph redundancy and must not guide selection. With ~600 forms and BPE-768, synthetic vocab×construction at 479k can fix constructional and all-known errors, but cannot confer meaning to 214 EN / 166 ES unseen forms. Since `W` reliably beat `S` in both languages (while `D` gained 0 pp on Spanish), 479k is already cramped for broader language learning. **Tradeoff:** synthetic construction expansion cheaply isolates syntactic binding without ontology drift, but stalls on unseen lemmas; natural-corpus pretraining generalizes across unseen lemmas and POS, but adds alignment overhead and likely requires ≥`W` capacity.

**Decisive low-cost comparison & counterexample**
On a fresh panel split into *known-vocab × novel-construction* vs *novel-vocab × known-construction*, compare corpus-pretrained `W` fine-tuned on the 118-ID contract against from-scratch `W` trained with synthetic construction/vocab variety, judged strictly on **paired graph**. *Counterexample:* “ajar” vs “not completely closed” defeats pure corpus priors (near-identical contexts, distinct polarity/degree); any unseen synonym outside the simulator defeats pure grounding.

**What would change my mind**
If >60% of the ~62% paired-graph gap sits in *known-vocab × novel-construction*, deferring natural corpus stands—compositional parsing is the bottleneck. Conversely, if corpus-pretrained `W` gains <10 pp on *novel-vocab* paired graph, ~2M parameters cannot hold broad lexical priors plus contract alignment, so capacity must scale first.

**Language alone vs grounding**
*Language alone* supplies open-vocabulary similarity, POS, and sense disambiguation, not reliable truth-conditional negation, scalar boundaries, or contract alignment. *Grounding* supplies truth conditions, negation-as-exclusion, and role invariance, not broad lexical coverage or natural syntactic diversity.

**Separating linguistic inference from reasoning & avoiding artificial ontologies**
Restrict the reader to atomic surface-to-fact extraction (roles, sense, polarity) and keep set elimination and multi-step closure in the frozen reasoner; track **paired graph** (32–38%), not **paired answer** (51–60%). Ground domain-agnostic linguistic primitives (negation, scalar degree, argument roles) across varied scenes, verifying transfer to held-out predicates rather than simulator-specific labels.
