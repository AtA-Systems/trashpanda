# Reproduce a result without training

## Check the two roads in under a minute

From the repository root, with Python 3.11 or newer (standard library only):

```sh
python3 ci/check_publication.py
```

This works offline. It checks the published 12B plan, summary and seed file hashes, reads the structured scores and paired counts, and checks the research indexes. Expect **96.88% convergent, 46.53% fork, 20/576 both correct**. A mismatch is a reason to inspect the checkout and revision, not to regenerate the evidence.

Follow the trail: [story](understand.md) → [report](record/COG-EXP-012B.md) → [protocol](../../historical/docs/experiments/cognition-slot-fidelity.md) → [plan](../../historical/reports/cognition/slot-fidelity/plan.json) → [summary](../../historical/reports/cognition/slot-fidelity/summary.json) → [decision](record/COG-J-011.md).

## Replay from saved predictions

With a full Git clone on Linux, use a disposable Python 3.11 environment. Installing dependencies may use the network. The checker itself runs offline, extracts the bundle into a temporary directory and reconstructs the exact source revision. From the Trashpanda root:

```sh
envdir=$(mktemp -d)
uv venv --python 3.11 "$envdir/venv"
uv pip install --python "$envdir/venv/bin/python" --torch-backend cpu -r ci/constraints-py311.txt
PATH="$envdir/venv/bin:$PATH" bash historical/verify.sh --roads
```

Expect 22 passing tests, including a recomputation of 90 cells from saved predictions. For a smaller pytest-only check of the other 21 tests, see the [historical setup](../../historical/README.md).

The [replay notes](../../historical/reports/cognition/slot-fidelity/README.md) explain row order and repeated worlds. This checks saved outputs. Repeating inference would need private checkpoint archives. Training another model is a different experiment.

## Check recent studies

The same publication check reads the [18Z counts](../../reports/cognition/18z-counts.csv). Expect Small, Wide and Deep to recover all facts on **621, 725 and 731** of 1,920 paired observations respectively, versus **986, 1,128 and 1,151** with correct answers in both languages. [Recompute the intervals](evidence/18z.md) without any weights.

For other results follow the evidence indexes: [15, retrospective only](evidence/15.md) · [16, component scaling](evidence/16.md) · [17, controlled readers](evidence/17.md) · [18A/B, diagnostics](evidence/18ab.md) · [18X/Y, synthetic transfer](evidence/18xy.md). Each distinguishes stored evidence, CPU fixtures and limits on replay. The experiment workers are not standalone deployment tools. Exact training and inference can require unpublished parent weights, prepared inputs and an external checkpoint supervisor. None is required to check the published counts. Do not substitute new examples for a spent evaluation panel.

## Run current code instead

The [tiny offline example](../getting-started-cognition.md) exercises the interfaces on CPU. Use a clean directory and fresh output paths. Passing the [current feature tests](../testing.md) checks mechanics, not the performance of a published model.
