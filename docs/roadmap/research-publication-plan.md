# Trashpanda research, documentation and website plan

**Proposal for review.** This is a publishing plan, not a change to the scientific milestones, a frozen protocol or authorization to run an experiment. Approval precedes creating milestones and issues.

## 1. What we're trying to find out

Can a developer talk to a model in Portuguese, work in Rust and Python, and get help as good as a contemporary frontier model from a desktop in their closet?

Trashpanda studies **modular cognition**. Our working hypothesis is that separating language interfaces from reasoning and specializing for the work at hand can preserve task quality at a fraction of the size of a general-purpose model. How much capacity goes toward facts, languages and unrelated tasks is an empirical question. Where knowledge should live remains open. Verify the original source before attributing the motivating argument to anyone.

Bilingual reading comprehension is a waypoint. It lets us ask whether the same core can answer from supplied evidence, recognize missing information and tolerate a change of language interface. Success there would not establish coding ability or desktop competitiveness. Keep the [scientific roadmap](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Roadmap) and its historical milestone identifiers intact.

### The Closet Computer Test

Before claiming success, publish a protocol defining the hardware envelope, chosen languages, held-out repository tasks, scoring, acceptable performance gap and dated frontier baselines. Include debugging, implementing changes and writing tests. Give systems comparable context, tools and attempt budgets. Disclose any remote assistance; the local candidate must run without a hosted model. Compare against a small non-modular alternative to isolate the benefit of modularity.

Report task outcomes and uncertainty alongside latency, peak RAM and VRAM, total and active parameters, training data and compute where known. Count the whole installed system, including auxiliary models. Mark unavailable numbers unknown. Never infer a parameter ratio from an undisclosed baseline. Show results by task and language, with failures and links to evidence, not a single global rank.

## 2. One record, several ways in

The main Trashpanda repository owns the research record. GitHub Pages renders it. Write explanatory Markdown once under `docs/`; link to code, raw evidence and papers rather than copying them into the website. Keep the README short and useful without a browser-based site.

| Reader | First stop | Next action |
| --- | --- | --- |
| Curious visitor | Illustrated explanation and a real experiment | Follow a surprising result to its limitations or read an article |
| Joining researcher | README → Start here → current research brief | Find the architecture, strongest evidence, failed approaches, active question, collaboration channel and next agreed task |
| Practitioner | Reproduction guide with prerequisites, cost and expected output | Verify published evidence on CPU, then try a small local example |

The current brief must state its revision, what is established, what is being tested and what would change the team's mind. Link to the latest reviewed journal entry and protocols rather than maintaining a second timeline. A new collaborator should be able to explain the work in **15 minutes** and run one offline evidence check within **an hour** on a prepared machine. Test both with someone outside the study team.

Explain the donation once in project history. Direct supply-chain users to [Apache FrontRange](https://github.com/apache/frontrange/). Retain implementation details needed to reproduce Trashpanda research, including historical software versions. Distinguish open source code from the rights to redistribute datasets, tokenizers, weights and papers.

## 3. Consolidate without disturbing active studies

1. **Inventory read-only.** Record exact commit IDs for both repositories, the Wiki, relevant branches and the deployed site. Compare `main` with `research/ms3-bilingual-reading` and the [earlier research repository](https://github.com/AtA-Systems/trashpanda-research) with `research/14a`. Check local and remote tips separately. Ask study owners which revisions are publishable; never assume a working tree or newest branch is a release.
2. **Map before copying.** List each source revision, path, digest, license, experiment ID, destination and disposition. Detect collisions by content, not just filename. Preserve `history-map.txt`, original authorship, commit references and the exact upstream revision used by historical runners. Review Wiki decisions and substantive discussion conclusions with their authors; link back to context.
3. **Import in isolation.** Use a fresh worktree and a separate reviewable change per evidence family. Preserve original relative paths within a historical snapshot, including manifest-covered Markdown. Reconstruct pinned source and symlink relationships in an isolated verification checkout. Keep historical tests out of normal test discovery. Do not graft historical runners onto current source or silently regenerate hashes.
4. **Verify before switching links.** Compare source and destination inventories, validate publication manifests and run the historical CPU evidence checks in their documented environment. Record unavailable dependencies separately from failures. Check that active research imports, commands and output paths are unchanged. Reconcile intervening commits with study owners before cutover.
5. **Retire only after review.** Maintain an old-to-new URL map, stable IDs and pointers from the Wiki and earlier repository. Archive only with explicit maintainer approval after outstanding work has a home. Keep the original histories accessible. Until then, identify which record is authoritative for each migrated study.

Never change an active checkout, Colab session, run directory, checkpoint, sampler state or frozen protocol as part of publication. No sweeping branch merges. Exclude private data, credentials and unapproved artifacts. Roll back a failed cutover by reverting the navigation or publication change, not by altering evidence.

## 4. Follow a claim back to the measurement

Give each experiment one stable landing page keyed by its existing ID. Use a small set of metadata fields for ID, title, milestone, status, revision and related studies. Generate catalogue and milestone views from these pages. Do not edit signed or hash-covered records to add metadata.

Each page answers:

- **Why?** Question, hypothesis, prior work and what outcome would count against it.
- **How?** Frozen protocol, controls, data, hardware, compute budget, code revision and deviations.
- **What happened?** Measurements, uncertainty, negative results, interpretation, limitations and next decision.
- **Can I check it?** Artifact locations, integrity checks, exact commands, expected outputs and missing or restricted inputs. Separate checking saved results from repeating training.

Label hypotheses, observations and interpretations explicitly. Link the explainer, finding, study, protocol, measurements and source revision in both directions where possible. Corrections supersede earlier interpretations with a dated note; they do not erase them.

Pilot this with the [red-road experiment](https://aboriginal-armadillo.com/field-notes/building-a-modular-model-in-the-open). Let readers change whether two roads share a destination. Ask what a correct destination actually tells us about following instructions. Verify both reported rates against the original measurements before publishing numbers.

## 5. Publications and ongoing work

| Record | Editorial rule |
| --- | --- |
| Research journal | Dated, academic and candid. Record failed tests, abandoned approaches, changes of mind and links to decisions. |
| Technical docs | Explain interfaces, invariants, alternatives and failure modes alongside runnable examples. Review with code changes. |
| Literature | Cite primary sources, review depth and specific implications for experiments. |
| Papers | Provide citation, author list, version, venue, DOI or external URL, code revision and supporting studies. Host a permitted version with rights noted; otherwise link out. |
| Public writing | Publish original explainers or index external posts with author, date and canonical link. Keep [the original open-model vision](https://aboriginal-armadillo.com/field-notes/trashpanda-truly-open-models) in historical context. |

Use Discussions for ideas and critique, issues for agreed work, and reviewed pull requests for changes to the record. A study closeout updates its landing page, journal and affected findings together. A second reader should be able to trace each claim without asking the author. Automate duplicate-ID, missing-reference, broken-link and evidence-integrity checks; keep scientific interpretation under human review.

## 6. Rocky's Workshop

**Homepage draft:** Your model doesn't need to know how to make [soup](https://www.mommybear.rocks/). Unless you're building a cooking assistant.

Follow immediately with the desktop developer story, the research question and two obvious routes: **Explore the science** and **Start contributing**. Show current findings, open questions and recent writing before asking people to participate.

- **Workshop:** playful illustrated explainers. Rocky is an original raccoon researcher in a faded teal jacket, round spectacles and a pencil behind one ear. A hand-painted countryside repair shop, late sunlight, scavenged hardware and a steaming ramen bowl set the scene. Use independent ingredients to explain composition, then show where the analogy breaks down.
- **Laboratory:** engineering diagrams, searchable experiment records, code and measurements. Use literal navigation labels: Understand, Research, Experiments, Publications, Journal and Contribute. Keep decoration away from results.
- **Notebook:** quiet typography for the academic journal, literature and papers. Make citations and permanent links easy to copy.

Start with rice paper `#FAF6E9`, ink `#293630`, teal `#39776D` and evening sky `#344E60`. Use egg yellow and chili red as accents, never the only status signal. Prepare an original character sheet, source art, asset credits and an explicit license decision before release. Do not imply exclusive rights or automatic public-domain status from Rocky's name.

After the evidence pilot, prototype a language and task selector. Show which hypothetical components change and which remain fixed. Label proposed capabilities clearly. No invented memory estimates, performance claims or download buttons. Provide keyboard operation, text equivalents, reduced motion and a useful static view.

## 7. Delivery and review gates

| Phase | Deliverable | Ready to proceed when… |
| --- | --- | --- |
| 1. Baseline | Revision inventory, ownership map and migration manifest | Study owners confirm boundaries, rights and active branches. |
| 2. Pilot | One preserved study and its end-to-end explanation | Checks pass from a clean checkout; a reviewer can trace the surprising result to code and evidence. |
| 3. Consolidate | Remaining records, Wiki decisions, journal, paper index and redirect map | Every inventoried item has a reviewed disposition; historical integrity and current CPU checks pass. |
| 4. Onboard | README, current brief, architecture and reproduction guides | A newcomer passes the 15-minute and one-hour checks. |
| 5. Publish | Research-first Docusaurus navigation, original artwork and accessible explainers | Preview passes search, link, mobile, keyboard, contrast and both-theme checks at the project base path. |
| 6. Cut over | Reviewed Pages release, old-entry pointers and publication checklist | Live routes and evidence links work, rollback is documented and maintainers approve any archival. |

Reuse the [existing website](../../website/README.md) and GitHub Actions workflow. Remove the alternate FrontRange brand selector from the research site during redesign. Keep the Pages deployment gate off for previews. Use the pinned Node version with `fnm`, run `npm ci`, `npm run typecheck` and `npm run build` in `website/`, then preview with `npm run serve`. Verify repository links against the revision that will actually be published. No study should have to finish, restart or change its environment for a website release.
