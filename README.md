# Trashpanda

**Can we replace one part of a model without retraining the rest—and still get good answers at a reasonable cost?**

Trashpanda studies modular model architectures. We want to know when independently trained components can work together as well as a single model, and what that costs in training, memory and response time. One way we test the interface is to change the input language while keeping the reasoning core fixed.

[Visit the research site](https://ata-systems.github.io/trashpanda/) · [Start here](docs/start-here.md) · [How the architecture works](docs/research/architecture.md)

## Try the Wikipedia assistant

[MS7 models](https://huggingface.co/trashpanda-ata/ms7-wiki-core) · [MS7 dataset](https://huggingface.co/datasets/trashpanda-ata/ms7-wiki-data) · [CPU notebooks](examples/README.md) · [Results and limits](reports/cognition/COG-EXP-021-report.md)

Run the released evidence selector with a frozen reader, or start with the simpler BM25 baseline. Always searching with MiniLM worked best across the four offline conditions. The model and data downloads are public and [pinned for reproduction](docs/research/reproduce.md#ms7-public-artifacts).

## Explore the research

These are preliminary experiment records. We have no reviewed or published findings yet.

- **What have we demonstrated so far?** Follow the [roadmap and milestones](docs/research/roadmap.md) to the [experiment records](docs/research/experiments.md).
- **What failed or remains unproven?** Read the [limits and negative results](docs/research/findings.md).
- **Can I check the work?** See [which measurements you can verify independently](docs/research/reproduce.md).
- **How can I help?** [Suggest a counterexample or a better test](docs/research/contribute.md). To document a study, follow the [research conventions](docs/research/publishing.md).

## Check stored measurements

From the repository root with Python 3.11 or newer:

```sh
python3 scripts/check_publication.py
```

This checks archived measurements from studies 12B and 18Z, along with the research indexes and links. It runs offline without a GPU and does not repeat training or inference.
