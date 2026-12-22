# Experiments and compute examples

> **Archived.** For current work, see the [research roadmap](research/roadmap.md).

[Executive summary](../README.md) · [Historical first-model plan](roadmap/first-model.md)

Colab and FineWeb-Edu are examples used while developing the first milestone.
They are not Trashpanda's product definition or required providers.

## Archived A100 records

The [historical production A100 run metadata](https://github.com/AtA-Systems/trashpanda/blob/6fcc22acce04893012b2e39d0a87777fdce2acf8/artifacts/production-a100-120/run-metadata.json)
and [first-model A100 benchmark](https://github.com/AtA-Systems/trashpanda/blob/6fcc22acce04893012b2e39d0a87777fdce2acf8/reports/first-model-a100-benchmark.json)
remain available at the pinned revision. They are curated historical records, not
a current production release or independently rerun finding. Their evaluation
scopes differ, so no quality comparison is established; the metadata does not
prove automatic provenance capture, faithful GPU recovery, or completion of the
configured 6B target. The old local artifact payloads are not part of the current
checkout.

## Optional FineWeb-Edu preparation

With the project's dependencies installed, add the optional dataset dependency:

```bash
python -m pip install -e '.[datasets]'
python scripts/prepare_fineweb_edu.py fineweb-prepared \
  --train-documents 30000 --validation-documents 1000 --allow-download
```

This explicitly downloads tokenizer assets and streams a dataset. If following the
offline quickstart in the same shell, unset its offline environment flags first.
Alternatively, provide a local tokenizer using `--tokenizer-cache` and omit
`--allow-download`; the dataset stream still needs network access. The adapter does
not download pretrained model weights.

The prepared sample contains far fewer than 6B unique tokens; repeat-enabled
training reuses sequences. Dataset approval, immutable source pinning, and
license/privacy review are not supplied by this example.

## Optional A100/Colab driver

The driver expects an already provisioned CUDA/BF16 environment and checked-out
source. It does not authenticate, provision, preserve a VM, or copy artifacts to
independent storage. For a deliberately bounded experiment:

```bash
python scripts/run_a100_production.py \
  --root /content/fineweb-benchmark --prepare --max-steps 2
# After copying the checkpoint to a fresh runtime, run a real continuation:
python scripts/run_a100_production.py \
  --root /content/fineweb-benchmark --resume /content/fineweb-benchmark/checkpoints/checkpoint-00000002.pt --max-steps 3
```

Omitting `--max-steps` requests the 6B-target recipe; it is not evidence that the
run has completed. Before a long run, address the
[training/recovery limitations](implementation/training.md), plan independent
checkpoint copies, and verify the actual CUDA environment and applicable dependency
licenses. CPU tests do not validate a GPU installation or guarantee runtime/cost.

The driver writes checkpoints and metrics under `checkpoints/`, creates `export/`,
and embeds evaluation and samples in `run-metadata.json`. It does not generate the
archived report layout. It accepts `--resume CHECKPOINT` and performs a real resumed
update, but the caller must preserve the prepared directory and use matching recipe
settings.
