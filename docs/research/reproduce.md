# Check a result without training

The checks below validate stored artifacts and repository wiring. They read the evidence that is already here; they do not rerun training or inference. No paid compute is needed.

## MS7 public artifacts

- [Model release at dbb09c5](https://huggingface.co/trashpanda-ata/ms7-wiki-core/tree/dbb09c5ef97f1adc5bac7b244e2cacbc6a6bff5f) — three selected SafeTensors exports, all 26 SDK validation states, scalar best/latest, calibrated thresholds and the tokenizer.
- [Dataset release at 0493195](https://huggingface.co/datasets/trashpanda-ata/ms7-wiki-data/tree/0493195d4f74d8f8967015eacf5ecdb1e53fc5b8) — exact training and development arrays, article attribution tables, 96 questions and 398 paragraphs. Six earlier versions are replacements, not extra hits in the main index.

No account or paid runtime is needed. Start with the [CPU notebooks](../../examples/README.md) or use the [release pins](../../reports/cognition/COG-EXP-021-hub.json) from the repository root. This example uses Python 3.11+ with `huggingface_hub` installed. It downloads the selected pretrained arm and the smaller development split, not the whole archive.

```python
from pathlib import Path
import hashlib, json
from huggingface_hub import hf_hub_download

pins = json.loads(Path("reports/cognition/COG-EXP-021-hub.json").read_text())
for kind, group, name in (("model", "weights", "weights/pre11.safetensors"),
                          ("dataset", "views", "dev.npz")):
    release = pins[kind]
    path = Path(hf_hub_download(release["repo"], name, repo_type=kind,
                                revision=release["revision"], token=False))
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != pins[group][name]["sha256"]:
            raise ValueError(name)
    print(path)
```

To check the results without downloading weights, run `PYTHONPATH=.:src python -m scripts.verify_ms7_eval` with NumPy installed. See the [study report](../../reports/cognition/COG-EXP-021-report.md) for replay requirements. The original Natural Questions views and Wikipedia assessment have different attribution and share-alike terms; see the [dataset card](https://huggingface.co/datasets/trashpanda-ata/ms7-wiki-data). For earlier work, the [checkpoint archive](https://huggingface.co/trashpanda-ata/experiment-checkpoints) and [dataset archive](https://huggingface.co/datasets/trashpanda-ata/experiment-datasets) are public too.

## Before requesting another GPU benchmark

Reuse a recorded calibration when the device, software, precision, architecture, attention and packing, batch shape and optimizer match. Check the measured unit: source bytes, examples and optimizer updates are not interchangeable.

| Workload | Prior measurement | Boundary |
| --- | --- | --- |
| S2 byte readers and writers | [T4 calibration and planning rates](../../reports/cognition/COG-EXP-020S2-report.md) · [Offline check](evidence/COG-EXP-020S2-evidence.md) | Synthetic FP16, one 10.72M-parameter model at a time. Use the [S2 reuse rule](record/COG-J-069.md). |
| 18Z bounded models | [T4 throughput comparison](../../reports/cognition/18z-t4-benchmark.md) | FP32, smaller networks and multiple CUDA graph streams. Not a rate for S2. |

For a new seed, dataset or longer run, first use the matching receipt and measure drift during already approved work. If something material changed, document what cannot be estimated and seek approval for only that missing measurement. A reference rate never authorizes an allocation.

## Check the two roads in under a minute

From the repository root, with Python 3.11 or newer and no network:

```sh
python3 scripts/check_publication.py
```

The checker verifies the archived 12B bundle digests, structured scores and paired counts, the archived 18Z count table, generated experiment/journal indexes, the migrated page map and local Markdown links. Expected values include **96.88% convergent**, **46.53% fork**, **20/576 both correct**, and 18Z paired-passage counts **621/1920**, **725/1920**, **731/1920**. If you use uv, `uv run --no-project python scripts/check_publication.py` is equivalent.

It checks stored measurements only. It cannot show that the model learned the intended rule or that a replacement is reliable on new tasks. A mismatch means inspect the checkout and evidence revision; do not regenerate frozen evidence.

Follow the trail: [story](understand.md) → [record](record/COG-EXP-012B.md) → [protocol](../../historical/docs/experiments/cognition-slot-fidelity.md) → [plan](../../historical/reports/cognition/slot-fidelity/plan.json) → [summary](../../historical/reports/cognition/slot-fidelity/summary.json) → [journal](record/COG-J-011.md).

## Replay from saved predictions

The historical replay requires a full Git clone, Linux, a disposable Python 3.11 environment and dependency installation; installation may use the network and is outside the offline check above:

```sh
envdir=$(mktemp -d)
uv venv --python 3.11 "$envdir/venv"
uv pip install --python "$envdir/venv/bin/python" --torch-backend cpu -r scripts/requirements-replay-py311.txt
PATH="$envdir/venv/bin:$PATH" bash historical/verify.sh --roads
```

This checks saved outputs, including a recomputation of 90 cells. It does not repeat inference from private checkpoints or train another model; that would be a new experiment. The [replay notes](../../historical/reports/cognition/slot-fidelity/README.md) explain row order and repeated worlds.

## Check recent studies

For the encoder studies, see the [MS5 evidence index](evidence/ms5.md) for protocols, measurements and replay requirements.

The offline checker reads the stored [18Z counts](../../reports/cognition/18z-counts.csv). [Evidence notes](evidence/18z.md) recompute intervals without weights and state the boundary between count checks and model evaluation. Other evidence indexes cover [16](evidence/16.md), [17](evidence/17.md), [18A/B](evidence/18ab.md) and [18X/Y](evidence/18xy.md); each distinguishes stored evidence, CPU fixtures and limits on replay.

For new work, first read [limits and negative results](findings.md), then follow [contribute](contribute.md) and the binding [publishing conventions](publishing.md). Do not substitute new examples for a spent evaluation panel.

## Check software behavior

If a protocol asks for a software check, use the repository’s [tests](../testing.md). Passing mechanics tests does not establish modular performance or reproduce a model result.
