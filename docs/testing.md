# Testing and CI

Trashpanda's required feature tests run on generated data and tiny CPU recipes. They do not need accounts, downloaded model weights, a GPU, or a runtime network connection. Installation may use the package index; runtime tests set the Hugging Face offline flags and use only project-owned tokenizers and fixtures.

Run the suite locally from a checkout with Python 3.11 or newer:

```bash
python -m pip install '.[test,provenance]'
python -m pytest -m 'unit or acceptance' --require-feature-deps
```

The `unit` group covers pure configuration, data, provenance, model construction and aggregation. The `acceptance` group runs both Llama and GPT-2 lifecycle/export checks and the local tiny-Llama federation workflow. `extended` is reserved for scheduled extra seeds and dependency compatibility runs. Every subprocess helper has a timeout and captures stdout/stderr; failed runs retain those logs in the pytest failure.

The pull-request workflow uses one pinned Linux CPU environment and runs the unit and acceptance groups. The nightly workflow adds extra seeds and a small Python/dependency compatibility matrix. Release validation builds a wheel and source distribution, installs the wheel in a clean environment outside the checkout, and runs the installed-package acceptance smoke in `scripts/release_smoke.py` (all model adapters plus local federation). Release validation retains distributions, hashes, the environment capture and smoke evidence but does not publish them.

Numerical equality claims are scoped to the same CPU environment: split training and uninterrupted training must have identical tensors, counters, sampler state and RNG state. Export logits use `atol=1e-6, rtol=1e-5`. Tests assert accounting, recovery, identity and valid artifacts; they do not gate on generated prose or on federation outperforming a baseline.

The cognition contract, data, core, language, memory, training, artifact and
metric suites use `@unit`; `tests/test_cognition_acceptance.py` uses
`@acceptance` so it runs under the existing CPU workflow's selector. Its offline
fixture interrupts/resumes, evaluates, moves and verifies a bundle, and replays
local episodes under a 300-second budget. It checks mechanics, not trained task
quality. Run just this feature with `uv run pytest -q tests/test_cognition_*.py`.

`tests/test_cognition_cli.py` additionally covers parser discovery, strict
preflight rejection, absolute stage ceilings, missing external memory,
incompatible modules, successful chronological recall and lost commit
acknowledgements. Artifact tests compare checkpoint and relocated-export
answers/status/read IDs with networking disabled; controlled EOS/read heads
make this a non-vacuous mechanics test, not an accuracy result. Memory fault
tests cover transaction rollback, index rebuild rollback and malformed replay
references. All of these retain the existing `unit` CI marker; no separate
workflow or verifier is introduced.

## Independent scaling and bilingual reading

The series 16–18 CPU fixtures use the existing unit and acceptance markers.
Run them without allocating a GPU, downloading corpora or preparing checkpoints:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q -rs -m 'unit or acceptance' tests/test_s1[678]*.py tests/test_read_s17d.py tests/test_train_s18*.py tests/test_bench_s18z.py
```

On a clean checkout, optional integration cases in `test_s18b2_parity.py`,
`test_s18y_alloc.py` and `test_s18z_data.py` skip without the verified 18B v2
pack. `test_s18_human.py` skips the pinned external-data check without the
inputs and PyArrow. Do not fetch those inputs for routine CI. Test fixtures
are not training runs. [Check reported measurements](research/reproduce.md)
separately.
