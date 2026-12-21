# Trashpanda

**Can a desktop in your closet compete with a frontier model on the work you actually do?**

Imagine asking for help in Portuguese on a Rust and Python project. How much of a general-purpose model would you need to keep? We study **modular cognition**: whether language components and a reasoning core can be trained independently, exchanged and scaled without retraining their partners.

English and Spanish components shared a frozen core on controlled tasks. We also [assembled a smaller system](docs/research/record/COG-EXP-016D.md) without joint training. A [larger reader](docs/research/record/COG-EXP-018Z.md) recovered more facts on unfamiliar synthetic wording, but missed most pairs. We haven't demonstrated frontier parity, ordinary reading comprehension or a desktop coding assistant.

**[Start here: the 15-minute research brief](docs/start-here.md)** · [Findings](docs/research/findings.md) · [Experiment catalogue](docs/research/experiments.md) · [Journal](docs/research/journal.md) · [Papers & writing](docs/research/publications.md) · [Literature register](docs/literature/README.md)

## Check a result without training

From the repository root with Python 3.11+, run `python3 ci/check_publication.py`. It checks the publication indexes and checks the archived 12B measurements and 18Z reader counts. Why did a 96.88% score fall to 46.53% when two roads went to different places? [Follow the evidence](docs/research/understand.md).

- **Researchers:** [Architecture](docs/research/architecture.md) · [Open questions](docs/research/record/Cognition-Questions.md) · [Roadmap](docs/research/roadmap.md) · [Historical evidence](historical/README.md)
- **Practitioners:** [Replay a study](docs/research/reproduce.md) · [Try the tiny CPU prototype](docs/getting-started-cognition.md) · [Technical reference](docs/README.md)
- **Contributors:** [Research workflow](CONTRIBUTING.md) · [Discussions](https://github.com/AtA-Systems/trashpanda/discussions) · [Agreed work](https://github.com/AtA-Systems/trashpanda/issues)

Looking for model supply-chain tooling? That work moved to [Apache FrontRange](https://github.com/apache/frontrange/). We keep the [original software documentation](docs/vision.md) to explain earlier runs. See [project history](docs/research/history.md) for how to trace the sources.
