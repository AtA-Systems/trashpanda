# MS5 evidence · What reaches the core?

[Scope](../ms5.md) · [Question register](../record/Cognition-Questions.md) · [Decisions](../journal.md)

Each report records the frozen source hashes, resource limits, actual hardware and reproduction boundary. An aggregate check is not an inference replay. No new reasoning core has been fitted.

| Study | Protocol and code | Measurements and checks |
|---|---|---|
| [019A](../record/COG-EXP-019A.md) | [Preflight](../ms5-preflight.md) · [Worlds](../../../scripts/ms5_worlds.py) · [Runner](../../../scripts/run_ms5a.py) · [Reduction](../../../scripts/ms5a_report.py) | [Report](../../../reports/cognition/ms5a.md) · [Counts](../../../reports/cognition/ms5a.json) · [Tests](../../../tests/test_run_ms5a.py) |
| [019B1](../record/COG-EXP-019B1.md) | [Protocol](../../experiments/cognition-ms5b1.md) · [Panels](../../../scripts/ms5b_worlds.py) · [Runner](../../../scripts/run_ms5b1.py) | [Report](../../../reports/cognition/ms5b1.md) · [Counts](../../../reports/cognition/ms5b1.json) · [Verifier](../../../scripts/verify_ms5b1.py) · [Tests](../../../tests/test_run_ms5b1.py) · [Retrospective audit](../../../reports/cognition/ms5b1-audit.md) |
| [019B2](../record/COG-EXP-019B2.md) | [Protocol](../../experiments/cognition-ms5b2.md) · [Amendment](../../experiments/cognition-ms5b2-recovery.md) · [Data](../../../scripts/ms5b2_data.py) · [Trainer](../../../scripts/train_ms5b2.py) · [Readout](../../../scripts/ms5b2_eval.py) | [Report](../../../reports/cognition/ms5b2.md) · [Counts](../../../reports/cognition/ms5b2.json) · [Verifier](../../../scripts/ms5b2_report.py) · [Tests](../../../tests/test_ms5b2_report.py) |
| [019B2A](../record/COG-EXP-019B2A.md) | [Protocol](../../experiments/cognition-ms5b2a.md) · [Worlds](../../../scripts/ms5b2a_worlds.py) · [Readout](../../../scripts/run_ms5b2a.py) | [Report](../../../reports/cognition/ms5b2a.md) · [Counts](../../../reports/cognition/ms5b2a.json) · [Tests](../../../tests/test_run_ms5b2a.py) |
| [019B2B](../record/COG-EXP-019B2B.md) | [Protocol](../../experiments/cognition-ms5b2b.md) · [Panels](../../../scripts/ms5b2b_data.py) · [Training](../../../scripts/train_ms5b2b.py) · [Selection](../../../scripts/ms5b2b_report.py) · [Readout](../../../scripts/ms5b2b_eval.py) | [Report](../../../reports/cognition/ms5b2b.md) · [Counts](../../../reports/cognition/ms5b2b.json) · [Verifier](../../../scripts/verify_ms5b2b.py) · [Tests](../../../tests/test_train_ms5b2b.py) |

Offline checks from the repository root in the research environment:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m pytest -q tests/*ms5*.py
uv run --no-sync python -B -m scripts.verify_ms5b1 reports/cognition/ms5b1.json
uv run --no-sync python -B -m scripts.ms5b2_report reports/cognition/ms5b2.json
uv run --no-sync python -B -m scripts.run_ms5b2a verify reports/cognition/ms5b2a.json
uv run --no-sync python -B -m scripts.verify_ms5b2b reports/cognition/ms5b2b.json
```
