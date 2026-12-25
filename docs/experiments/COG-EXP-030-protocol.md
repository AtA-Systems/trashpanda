# Two-module maintenance under paired wording and public feedback

Owner: [COG-EXP-030](../research/record/COG-EXP-030.md)

## Question and scope

How often can a T4-deployable assistant fix two interacting modules, retain behavior not covered by the visible examples, and recover after limited feedback? Do outcomes change when a lead requirement is expressed as a prohibition or double negative? This is an exploratory diagnostic, not a software architecture leaderboard. The 12 original cases are small and hand-authored. They cannot estimate success rates for full repositories or isolate grammatical negation from all other wording differences.

## Panel and intervention

Use all 12 [maintenance cases](../../scripts/ms8_cases.py) in source order. Each has two independent requests: first the direct phrasing, then the negative phrasing. Only the lead sentence changes; both prompts include the same detailed specification, starter modules and public checks. No session history is shared. The negative phrasing does not always contain two explicit negatives. For example, acknowledging queued work after successful delivery is contrasted with never acknowledging work whose delivery did not succeed. The underlying contract in both still requires removal on normal return even for a falsy result. The hidden and public tests are frozen before inference. Hidden means omitted from the model request and feedback, not secret from readers. Preflight requires that all starter pairs fail their public checks and all reference pairs pass public and full checks in WASI.

Use the [function-generation configurations](COG-EXP-029-protocol.md) C7, III and TIT in that order: a quantized code specialist, intact Instruct and a middle exchange. This is a deployment comparison; no Thinking control or causal claim about hybrid superiority. One Tesla T4, seed 42, batch four for first responses and at most four for repairs, greedy, 1,024 new tokens per response. One hour per arm including loading and grading, no extensions past 26 December 2026 15:17 UTC. Stop without scoring incomplete panels. Do not tune tasks, order or instructions between arms.

## Evaluation and repair

The [runner](../../scripts/ms8_repair.py) requests exactly two complete fenced Python modules in the supplied dependency order. It strips explicit reasoning sections, extracts two nonempty recognized blocks and rejects missing or extra recognized blocks. It does not fix code. Register both modules in the isolated Python guest before loading their bodies. Evaluate only in the pinned CPython WASI sandbox, not native Python. Public failures receive one follow-up containing the previous response and only its failure category (format, assertion, syntax, runtime or timeout), asking for both modules again. Do not retry a public pass. Recheck public verdicts in fresh guests after generation. A mismatch is a grading problem, not a model loss. Run combined public and hidden checks on public passes. Hidden failures are never fed back.

Report first-response public and full-suite pass counts by wording, public passes failing the combined suite, format failures, caps, repair attempts, recovered full passes and final full passes. A first public pass is carried forward unchanged. Tabulate the four paired outcomes by case before and after repair. Treat the 12 cases as pairs, not 24 independent observations. No confirmatory significance threshold or external comparators. For each model inspect the first source-order example, when available, of a wording-dependent full pass, a hidden regression after public success and a successful repair. Break ties by direct wording first. Distinguish output-format failures and test limitations from logical errors. Any extra diagnostic probes are post-hoc and cannot change scores. Record elapsed time including public checks, peak GPU allocation and recovery decisions.

## Replay

Use the same packages as the function study, with Wasmtime 51.0.0 available during generation and grading. Prepare the verified archive on both machines if separating generation and grading. Keep private transcripts out of version control. Replace C7 with the other registered arms as needed.

```sh
python -m scripts.ms8_wasi setup
python -m pytest -q tests/test_ms8_cases.py tests/test_ms8_repair.py
python -m scripts.ms8_repair --arm C7 > runs/C7-repair.private.jsonl
python -m scripts.ms8_repair --grade runs/C7-repair.private.jsonl > runs/C7-repair.jsonl
python -m scripts.ms8_repair --score runs/C7-repair.jsonl
```
