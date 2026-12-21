# Contributing to Trashpanda

[Start with the research brief](docs/start-here.md). A software fix needs a regression case, not a research proposal. A new experiment starts with a question, not a training run.

## Where work belongs

Use [Discussions](https://github.com/AtA-Systems/trashpanda/discussions) for ideas and challenges, [issues](https://github.com/AtA-Systems/trashpanda/issues) for agreed work and reviewed pull requests here for the record. The [Wiki import](docs/research/history.md) preserves prior decisions. Don't maintain a second journal there. Open new research and software changes here, not in the historical repository.

## Research checklist

1. Consult the [questions](docs/research/record/Cognition-Questions.md), [journal](docs/research/journal.md) and [roadmap](docs/research/roadmap.md). Discuss alternatives and what would distinguish them. Record relevant papers and software in the [literature register](docs/literature/README.md), distinguishing prior design influences from later interpretation. Open a [research issue](.github/ISSUE_TEMPLATE/research.md) only for agreed work.
2. Confirm the study owner, base branch, input rights, compute approval and stopping rules. Freeze a protocol under `docs/experiments/` with data identities, controls, split, budgets, seeds, selection and analysis. Do not tune against held-out results.
3. Give each experiment a stable `docs/research/record/COG-EXP-….md` page. Start with an H1 question, then a metadata line like `**COG-EXP-012B · MS2 · Reported**`. Use `Deferred` for deferred work. Link a new evidence index under `docs/research/evidence/` to the pinned protocol, code, tests and reviewed reports. Do not modify `historical/`, active output paths or records covered by manifests.
4. Include uncertainty, negative results, costs, limits, recovery decisions and exact reproduction commands. Distinguish checks of stored measurements from rerunning training. No credentials, private panels, personal infrastructure, unreviewed weights or unlicensed data.
5. Add `COG-J-….md` in the same record directory with an H1, a `[COG-J-… · Journal](../journal.md)` link, date, prior question, evidence, decision, alternatives and what would reopen them. Cross-link the study, journal and affected findings. Use dated follow-ups for corrections. Update the brief and question register when conclusions change.
6. Run `python3 ci/check_publication.py --write` and review the regenerated `experiments.md` and `journal.md`. Run `python3 ci/check_publication.py` without flags to verify. Have another reader trace the claim to its measurement.

## Software and website

Use a short-lived branch and focused PR. Explain impact, compatibility and any migration. Run the [CPU checks](docs/testing.md) and affected workflows. Report commands, results, skips and limitations. For documentation, edit Markdown once in `docs/` and follow the [website guide](website/README.md) for type checking, production build and preview. After merge, reply with evidence and close only the work actually completed. Delete merged topic branches, not shared research branches.
