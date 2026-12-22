# MS5 evidence · What reaches the core?

[Scope](../ms5.md) · [Question register](../record/Cognition-Questions.md) · [Decisions](../journal.md)

[E.2 retrospective](../../../reports/cognition/ms5e2-forensics.md) · [Receipt](../../../reports/cognition/ms5e2-forensics.json) · [Replay](../../../scripts/ms5e2_forensics.py) · [Tests](../../../tests/test_ms5e2_forensics.py)

[Context diagnostic](../../experiments/cognition-ms5e2-context.md) · [Report](../../../reports/cognition/ms5e2-context.md) · [Replay checks](../../../tests/test_replay_ms5e2_context.py)

[E.W0 design](../../experiments/cognition-ms5ew.md) · [Inventory lock](../../experiments/cognition-ms5ew0.md) · [Anonymous capacity](../../../reports/cognition/ms5ew-capacity.md) · [Receipt](../../../reports/cognition/ms5ew-capacity.json) · [Replay](../../../scripts/ms5ew_capacity.py)

[E.W1 CPU protocol](../../experiments/cognition-ms5ew1.md) · [Untrained specialist](../../../src/trashpanda/cognition/tool_core.py) · [Cost screen](../../../reports/cognition/ms5ew1.md) · [Offline replay](../../../scripts/ms5ew_verify.py)

[E.W2 concurrent GPU protocol](../../experiments/cognition-ms5ew2.md) · [T4 results](../../../reports/cognition/ms5ew2.md) · [Runner](../../../scripts/ms5ew2_gpu.py) · [Replay](../../../scripts/ms5ew2_verify.py)

Each report records the frozen source hashes, resource limits, actual hardware and reproduction boundary. These are provisional experiment records; an aggregate check is not an inference replay.

## Execution and replay boundaries

- **E.1:** The [original report](../../../reports/cognition/ms5e1.md), [locked execution traces](../../../reports/cognition/ms5e1-traces.json.gz) and [execution lock](../../experiments/cognition-ms5e1-run.md) are the observations. The later [corrected audit](../../../reports/cognition/ms5e1-review.md) and [verifier](../../../scripts/ms5e1_report.py) validate the retained archive, transport and source custody; they do not rerun the model or replace the original execution. The original plan is checked against its archived pre-review sources.
- **W0:** The [design](../../experiments/cognition-ms5ew.md) and [inventory lock](../../experiments/cognition-ms5ew0.md) define a deterministic capacity enumeration, not a model or inference run. Reproduce its arithmetic with the [report](../../../reports/cognition/ms5ew-capacity.md), [receipt](../../../reports/cognition/ms5ew-capacity.json), [replay code](../../../scripts/ms5ew_capacity.py) and [tests](../../../tests/test_ms5ew_capacity.py).
- **W1:** The [CPU protocol](../../experiments/cognition-ms5ew1.md) ran an actual untrained-specialist stream and a separate scripted control stream. Scripted control success is not learned success. The [report](../../../reports/cognition/ms5ew1.md), [observation archive](../../../reports/cognition/ms5ew1.json.gz), [replay verifier](../../../scripts/ms5ew_verify.py) and [replay tests](../../../tests/test_replay_ms5ew1.py) reconstruct the recorded transport and reduction; they do not recreate neural outputs.
- **W2:** The [concurrent GPU protocol](../../experiments/cognition-ms5ew2.md) measured the engineering screen only. The [report](../../../reports/cognition/ms5ew2.md), [runner](../../../scripts/ms5ew2_gpu.py), [replay verifier](../../../scripts/ms5ew2_verify.py) and [replay tests](../../../tests/test_replay_ms5ew2.py) separate the measured timing from offline reduction. W2 did not train or score a tool core.

- **W3:** The [full anonymous workload and three parallel fits](../../../reports/cognition/COG-EXP-019EW3-report.md) completed under the [W3 protocol](../../experiments/cognition-ms5ew3.md). The [receipt](../../../reports/cognition/ms5ew3.json) records all 120 validation snapshots. [Offline verification](../../../scripts/ms5ew3_report.py) requires the retained archives and worker-visible inputs. The separate [confirmation and replay](COG-EXP-019EW3-evidence.md) used the three locked selections. The panel is spent.

W0–W3 do not reopen the failed [E.2 language gate](../../experiments/cognition-ms5e2-language.md), spend language groups or establish bilingual interchange.

| Study | Protocol and code | Measurements and checks |
|---|---|---|
| [019A](../record/COG-EXP-019A.md) | [Preflight](../ms5-preflight.md) · [Worlds](../../../scripts/ms5_worlds.py) · [Runner](../../../scripts/run_ms5a.py) · [Reduction](../../../scripts/ms5a_report.py) | [Report](../../../reports/cognition/ms5a.md) · [Counts](../../../reports/cognition/ms5a.json) · [Tests](../../../tests/test_run_ms5a.py) |
| [019B1](../record/COG-EXP-019B1.md) | [Protocol](../../experiments/cognition-ms5b1.md) · [Panels](../../../scripts/ms5b_worlds.py) · [Runner](../../../scripts/run_ms5b1.py) | [Report](../../../reports/cognition/ms5b1.md) · [Counts](../../../reports/cognition/ms5b1.json) · [Verifier](../../../scripts/verify_ms5b1.py) · [Tests](../../../tests/test_run_ms5b1.py) · [Retrospective audit](../../../reports/cognition/ms5b1-audit.md) |
| [019B2](../record/COG-EXP-019B2.md) | [Protocol](../../experiments/cognition-ms5b2.md) · [Amendment](../../experiments/cognition-ms5b2-recovery.md) · [Data](../../../scripts/ms5b2_data.py) · [Trainer](../../../scripts/train_ms5b2.py) · [Readout](../../../scripts/ms5b2_eval.py) | [Report](../../../reports/cognition/ms5b2.md) · [Counts](../../../reports/cognition/ms5b2.json) · [Verifier](../../../scripts/ms5b2_report.py) · [Tests](../../../tests/test_ms5b2_report.py) |
| [019B2A](../record/COG-EXP-019B2A.md) | [Protocol](../../experiments/cognition-ms5b2a.md) · [Worlds](../../../scripts/ms5b2a_worlds.py) · [Readout](../../../scripts/run_ms5b2a.py) | [Report](../../../reports/cognition/ms5b2a.md) · [Counts](../../../reports/cognition/ms5b2a.json) · [Tests](../../../tests/test_run_ms5b2a.py) |
| [019B2B](../record/COG-EXP-019B2B.md) | [Protocol](../../experiments/cognition-ms5b2b.md) · [Panels](../../../scripts/ms5b2b_data.py) · [Training](../../../scripts/train_ms5b2b.py) · [Selection](../../../scripts/ms5b2b_report.py) · [Readout](../../../scripts/ms5b2b_eval.py) | [Report](../../../reports/cognition/ms5b2b.md) · [Counts](../../../reports/cognition/ms5b2b.json) · [Verifier](../../../scripts/verify_ms5b2b.py) · [Tests](../../../tests/test_train_ms5b2b.py) |
| [019C0](../record/COG-EXP-019C0.md) | [Protocol](../../experiments/cognition-ms5c.md) · [Worlds](../../../scripts/ms5c_worlds.py) · [Boundary check](../../../scripts/ms5c_preflight.py) | [Report](../../../reports/cognition/ms5c-preflight.md) · [Counts](../../../reports/cognition/ms5c-preflight.json) · [Tests](../../../tests/test_ms5c_preflight.py) |
| [019C1](../record/COG-EXP-019C1.md) | [Design](../../experiments/cognition-ms5c1.md) · [Probe](../../experiments/cognition-ms5c1-run.md) · [Execution](../../experiments/cognition-ms5c1-fit.md) · [Trainer](../../../scripts/train_ms5c1.py) · [Readout](../../../scripts/ms5c1_eval.py) | [Report](../../../reports/cognition/ms5c1.md) · [Counts](../../../reports/cognition/ms5c1.json) · [Verifier](../../../scripts/ms5c1_report.py) · [Audit](../../../reports/cognition/ms5c1-audit.json) |
| [019C2](../record/COG-EXP-019C2.md) | [Design](../../experiments/cognition-ms5c2.md) · [Panels](../../../scripts/ms5c2_data.py) · [Preparation](../../../scripts/ms5c2_prepare.py) · [Trainer](../../../scripts/train_ms5c2.py) | [Report](../../../reports/cognition/ms5c2.md) · [Masks](../../../reports/cognition/ms5c2.json) · [Verifier](../../../scripts/ms5c2_report.py) · [Tables](../../../scripts/ms5c2_tables.py) |
| [019C3](../record/COG-EXP-019C3.md) | [A](../../experiments/cognition-ms5c3-probe.md) · [B/C](../../experiments/cognition-ms5c3.md) · [Panels](../../../scripts/ms5c3_data.py) · [Resampling](../../../scripts/ms5c3_balance.py) · [Trainer](../../../scripts/train_ms5c3.py) | [Report](../../../reports/cognition/ms5c3.md) · [Probe](../../../reports/cognition/ms5c3-probe.json) · [Masks](../../../reports/cognition/ms5c3.json) · [Tables](../../../scripts/ms5c3_tables.py) |
| [019D](../record/COG-EXP-019D.md) | [Design](../../experiments/cognition-ms5d.md) · [Preflight](../../experiments/cognition-ms5d-preflight.md) · [Execution](../../experiments/cognition-ms5d-run.md) · [Trainer](../../../scripts/train_ms5d.py) · [Swap](../../../scripts/ms5d_eval.py) | [Report](../../../reports/cognition/ms5d.md) · [Observations](../../../reports/cognition/ms5d.json) · [Custody](../../../reports/cognition/ms5d-run.json) · [Verifier](../../../scripts/ms5d_report.py) |
| [019C4](../record/COG-EXP-019C4.md) | [Option A](../../experiments/cognition-ms5c4.md) · [Panel](../../../scripts/ms5c4_data.py) · [Readout](../../../scripts/ms5c4_eval.py) | [Report](../../../reports/cognition/ms5c4.md) · [Masks](../../../reports/cognition/ms5c4.json) · [Verifier](../../../scripts/ms5c4_report.py) · [Tests](../../../tests/test_ms5c4.py) |
| [019E0](../record/COG-EXP-019E0.md) | [Protocol](../../experiments/cognition-ms5e0.md) · [Runner](../../../scripts/ms5e0.py) · [Tests](../../../tests/test_ms5e0.py) | [Report](../../../reports/cognition/ms5e0.md) · [Fields](../../../reports/cognition/ms5e0.json) · [Review](../../../reports/cognition/ms5e0-review.md) · [Recombination](../../../scripts/ms5e0_review.py) · [Replay data](../../../reports/cognition/ms5e0-review.json) |
| [019E0B](../record/COG-EXP-019E0B.md) | [Protocol](../../experiments/cognition-ms5e0b.md) · [Runner](../../../scripts/ms5e0b.py) · [Tests](../../../tests/test_ms5e0b.py) | [Report](../../../reports/cognition/ms5e0b.md) · [Fields and counts](../../../reports/cognition/ms5e0b.json) |
| [019E1](../record/COG-EXP-019E1.md) | [Lock](../../experiments/cognition-ms5e1-run.md) · [Runtime](../../../src/trashpanda/cognition/lookup.py) · [Runner](../../../scripts/ms5e1.py) | [Report](../../../reports/cognition/ms5e1.md) · [Inventory](../../../reports/cognition/ms5e1-inventory.md) · [Replay](../../../scripts/ms5e1_report.py) · [Review](../../../reports/cognition/ms5e1-review.md) |
| [019E2L](../record/COG-EXP-019E2L.md) | [Symbolic audit](../../../reports/cognition/ms5e2-symbolic.md) · [Language lock](../../experiments/cognition-ms5e2-language.md) · [Collector](../../../scripts/ms5e2_language.py) | [Report](../../../reports/cognition/ms5e2-language.md) · [Counts](../../../reports/cognition/ms5e2-language.json) · [Replay](../../../scripts/ms5e2_language_report.py) |

[W3 · Anonymous lookup](COG-EXP-019EW3-evidence.md) · [EB1 · Bilingual handoff](COG-EXP-019EB1-evidence.md) · [F.0a · Conversation screen](COG-EXP-019F0-evidence.md) · [MS5 closure](../record/COG-J-068.md)

**MS5C.4 inventory (no scoring):** [Frozen identity and group audit](../../../reports/cognition/ms5c4-inventory.md) · [Counts](../../../reports/cognition/ms5c4-inventory.json) · [Code](../../../scripts/ms5c4_inventory.py) · [Tests](../../../tests/test_ms5c4_inventory.py).

Offline checks from the repository root in the research environment:

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --no-sync python -B -m pytest -q tests/*ms5*.py
uv run --no-sync python -B -m scripts.verify_ms5b1 reports/cognition/ms5b1.json
uv run --no-sync python -B -m scripts.ms5b2_report reports/cognition/ms5b2.json
uv run --no-sync python -B -m scripts.run_ms5b2a verify reports/cognition/ms5b2a.json
uv run --no-sync python -B -m scripts.verify_ms5b2b reports/cognition/ms5b2b.json
uv run --no-sync python -B -m scripts.ms5c1_report verify reports/cognition/ms5c1.json
uv run --no-sync python -B -m scripts.ms5c2_tables reports/cognition/ms5c2.json
uv run --no-sync python -B -m scripts.ms5d_report verify reports/cognition/ms5d.json
uv run --no-sync python -B -m scripts.ms5e0 verify reports/cognition/ms5e0.json
uv run --no-sync python -B -m scripts.ms5e0_review reports/cognition/ms5e0.json reports/cognition/ms5e0-review.json
uv run --no-sync python -B -m scripts.ms5e0b verify reports/cognition/ms5e0b.json
uv run --no-sync python -B -m scripts.ms5e1_report reports/cognition/ms5e1-traces.json.gz reports/cognition/ms5e1.json
uv run --no-sync python -B -m scripts.ms5e2_language_report reports/cognition/ms5e2-language.json.gz reports/cognition/ms5e2-language.json
uv run --no-sync python -B -m scripts.ms5e2_context_report reports/cognition/ms5e2-context.json.gz reports/cognition/ms5e2-context.json
```
