---
name: Research investigation
about: Track an agreed investigation, not a speculative idea or compute authorization
title: ''
---

<!-- Read docs/research/publishing.md and CONTRIBUTING.md first. Use the publication
contract for IDs, filenames, ownership and page shape. Use Discussions for ideas. -->

## Question and milestone

<!-- Question, one COG-RQ-### row, milestone MSn, roadmap link, alternatives and
any relevant existing journal or evidence links. -->

## Owner and scope

<!-- Study owner, proposed study ID, base branch, scope, data/input rights,
resource boundary, explicit out-of-scope work and explicit compute authorization. -->

## Frozen test

<!-- Link the frozen protocol. It owns the design, data rights, budgets,
comparison, controls, selection and stopping rules. State the acceptance checks
and what would count as a negative or inconclusive result. A proposal does not
authorize compute. -->

## Records and verification

<!-- Planned report, evidence and COG-J-### follow-up paths, with the canonical
owner. Keep observed metrics/runtime in the report, replay in evidence and the
decision in the journal. After the work, run:
uv run --no-project python scripts/check_publication.py --write
uv run --no-project python scripts/check_publication.py
uv run --no-project --with pytest python -m pytest -q -m unit tests/test_publication.py
Do not modify frozen protocols, historical evidence, manifests or active output paths. -->

## Review and security checklist

<!-- Confirm before review:
- no private data, credentials, personal tooling or unapproved artifacts;
- no implicit compute authorization;
- ordinary relative Markdown links resolve;
- generated catalogue and journal pages are not hand-maintained;
- the study moves from Proposed to Complete only after agreed work and replay;
- no temporary snapshot Git hashes are used. -->
