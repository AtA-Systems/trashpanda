# Contributing to Trashpanda

Start with the [research overview](docs/start-here.md) and [publication contract](docs/research/publishing.md). The publication contract owns research IDs, filenames, page ownership and record shape; use it instead of duplicating those rules here.

## Research workflow

Use [Discussions](https://github.com/AtA-Systems/trashpanda/discussions) for exploratory ideas and [issues](https://github.com/AtA-Systems/trashpanda/issues) for agreed work. For a study:

1. Start from the [roadmap](docs/research/roadmap.md), choose the relevant milestone, and state the question, owner and scope.
2. Link the frozen protocol before any run. A proposal or issue does not authorize compute; get explicit authorization for the agreed resource boundary.
3. Run only the agreed scope. Record negative or inconclusive results, uncertainty, costs, limits and reproduction boundaries.
4. Keep each fact in its owner page and link the study, evidence and dated journal decision. Do not edit frozen protocols, manifests, historical evidence or active output paths.
5. Regenerate the indexes and run the checks (uv may need to download pytest):

```sh
uv run --no-project python scripts/check_publication.py --write
uv run --no-project python scripts/check_publication.py
uv run --no-project --with pytest python -m pytest -q -m unit tests/test_publication.py
```

Before requesting review, check that:

- no private data, credentials, personal tooling or unapproved artifacts are included;
- there is no implicit compute authorization;
- ordinary relative Markdown links resolve and no temporary snapshot Git hashes are used;
- generated catalogue and journal pages were checked, not hand-maintained;
- the study status moves from `Proposed` to `Complete` only when the agreed work and replay are complete; and
- frozen protocols, historical evidence and active output paths remain unchanged.

The checker validates stored receipts, names, links, ownership and generated pages. A passing check is not a review of a finding.

## Software and website

Use a focused pull request. Explain compatibility and run the affected CPU checks and workflows. For documentation, edit Markdown in `docs/` and follow the [website guide](website/README.md) for type checking, production build and preview. Report commands, results, skips and limitations.
