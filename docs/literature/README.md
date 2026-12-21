# Research literature register

Use this index to find prior work, check what influenced a decision, and
identify claims that need closer review before publication. It is a working
collection, not a systematic review or a claim of novelty. Import
[bibliography.bib](bibliography.bib) for full titles, authors and source URLs.
Preprint years refer to first posting. Cite software separately from a paper.

## Index

| Citation key | Source and reading notes | Encounter evidence | Review depth |
| --- | --- | --- | --- |
| `kim2020cogs` | [COGS: generalization across constructions](compositional-generalization.md#cogs) | 18B2 design | Abstract |
| `keysers2019cfq` | [CFQ: separating atoms from compounds](compositional-generalization.md#cfq) | 18B2 design | Abstract |
| `mccoy2019hans` | [HANS: shortcut counterexamples](compositional-generalization.md#hans) | 18B2 design | Abstract |
| `petit2023structural` | [Structural parsing on COGS](compositional-generalization.md#structural-parsing) | 18B2 design | Abstract |
| `herzig2021intermediate` | [Intermediate representations](modular-neural-architectures.md#intermediate-representations) | 18B2 design | Abstract |
| `mao2019nscl` | [Neuro-Symbolic Concept Learner](modular-neural-architectures.md#concept-learning) | Background | Abstract |
| `pfeiffer2020madx` | [MAD-X: cross-lingual adapters](multilingual-representations.md#mad-x) | Background | Abstract |
| `pilehvar2018wic` | [WiC: context-sensitive meaning](reasoning-and-grounding.md#wic) | Background | Abstract |
| `yang2024drt` | [DRT: scope and binding](reasoning-and-grounding.md#scope-and-binding) | Background | Abstract |
| `qiu2022scale` | [Scaling semantic parsers](scaling-and-efficiency.md#model-scale) | Background | Abstract |
| `zengLatentAudit` | [Latent channel utility](latent-communication.md#latent-audit) | After 18Z freeze | Code review |

**Backfill, 2026-12-21.** The five design sources were cited by
[18B2](../experiments/cognition-18b2.md) at revision `a80b05c` (2026-12-20).
That is a latest-known date for discovery, not an exact first reading.
Background entries were discussed during the 18B2 literature search; exact
discovery dates and direct design influence are unverified. The latent-audit
project was shared on 2026-12-21 after 18Z revision `ae5bdf3`. Review depth
records what was checked for this register. None is an independent reproduction.

## Adding a source

1. Check for an existing DOI, preprint ID or repository. Add a stable key to
   the bibliography and one index row linking to a topic note. Record the
   encounter date or best evidence; use **unknown** rather than inventing one.
2. In the note, link the primary source and the relevant protocol or report.
   Separate what the authors tested and found from our interpretation.
   Include a limitation, counterexample or point of disagreement. For a
   project, pin the reviewed revision and identify the files examined.
3. Mark **discovered**, **abstract**, **full text**, **code review** or
   **reproduced**. These can overlap. Reproduction requires a linked report
   with commands, versions, results and discrepancies. Before citing a
   specific result in a paper, verify it against the full text and record
   the page, table or figure and version.
4. If it affects a decision, cite the key in the new protocol or amendment.
   Keep retrospective comparisons separate; never rewrite a frozen rationale.
   Date substantive changes to an interpretation and retain the earlier view.

### Note template

```markdown
## Short descriptive heading

[Primary source](URL) · `citationKey` · encountered YYYY-MM-DD or unknown
**Source:** Question, method, finding and scope. Pin version and location.
**Our reading:** Relationship to [experiment](relative-link), limitation,
and what evidence would change this interpretation.
```
