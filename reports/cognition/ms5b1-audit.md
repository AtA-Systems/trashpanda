# MS5B.1 retained fact audit

Retrospective, descriptive only. Each arm has 128 passages × two input languages × three starts per family. These are repeated predictions, not independent trials or the paired scores in the original decision. No new panel, training or inference.

## Surplus and missing records

Exclude the final query slot and blank predicates. Match full eight-field tuples as multisets within each row. Surplus = extra copies of gold tuples + distinct unsupported tuples + further copies of those unsupported tuples. Missing counts unmatched gold occurrences separately. Overflow hides the entire fact grid; all diagnostics exclude those rows (— / null if none observable).

|Family|Arm|Observed|Overflow|Exact rows|Extra rows|Surplus|Gold repeats|Unsupported distinct|Unsupported repeats|Missing rows|Missing|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|action|whole|768|0|768|0|0|0|0|0|0|0|
|action|segmented|768|0|1|767|1781|119|1459|203|242|442|
|combined|whole|768|0|762|6|6|0|6|0|6|6|
|combined|segmented|128|640|1|127|356|0|316|40|126|271|
|context|whole|768|0|0|768|928|67|861|0|768|928|
|context|segmented|768|0|2|766|1163|0|1158|5|448|512|
|day|whole|768|0|768|0|0|0|0|0|0|0|
|day|segmented|768|0|0|768|2144|11|2114|19|524|708|
|direct|whole|768|0|768|0|0|0|0|0|0|0|
|direct|segmented|768|0|768|0|0|0|0|0|0|0|
|edge|whole|768|0|0|374|384|0|382|2|768|1120|
|edge|segmented|768|0|767|1|1|0|1|0|1|1|
|independent|whole|768|0|0|475|498|0|498|0|768|1234|
|independent|segmented|768|0|768|0|0|0|0|0|0|0|
|mixed|whole|768|0|0|336|342|0|342|0|768|1094|
|mixed|segmented|768|0|767|1|1|0|1|0|1|1|
|note|whole|768|0|767|1|1|0|1|0|1|1|
|note|segmented|768|0|0|768|2050|37|1988|25|432|531|
|polarity|whole|768|0|643|125|146|18|126|2|125|146|
|polarity|segmented|558|210|225|282|453|67|376|10|90|134|
|reconnect|whole|768|0|0|678|955|0|955|0|768|2010|
|reconnect|segmented|768|0|767|1|1|0|1|0|1|1|
|roles|whole|768|0|758|10|10|0|10|0|10|10|
|roles|segmented|768|0|765|3|3|0|3|0|3|3|
|sense|whole|768|0|768|0|0|0|0|0|0|0|
|sense|segmented|768|0|2|766|1746|24|1708|14|573|718|

## Action and note: what changed?

Count each distinct unsupported tuple once per row. A present subject is a person in that row’s gold facts; an invented name is a known name absent from them. Blank and non-name subjects are separate. A gold payload matches all seven other fields together: with a present subject this is a wrong binding to another person’s payload. Recombined means each field occurs in its column but not together; off support means at least one field is absent from its gold column.

|Family|Arm|Subject|Gold payload|Recombined|Off support|
|---|---|---|---:|---:|---:|
|action|whole|present|0|0|0|
|action|whole|invented_name|0|0|0|
|action|whole|blank|0|0|0|
|action|whole|non_name|0|0|0|
|action|segmented|present|31|35|602|
|action|segmented|invented_name|129|23|291|
|action|segmented|blank|1|0|155|
|action|segmented|non_name|161|8|23|
|note|whole|present|0|0|0|
|note|whole|invented_name|1|0|0|
|note|whole|blank|0|0|0|
|note|whole|non_name|0|0|0|
|note|segmented|present|209|0|508|
|note|segmented|invented_name|842|0|380|
|note|segmented|blank|5|0|25|
|note|segmented|non_name|17|0|2|

**Action, segmented:** 498 rows added unsupported facts while retaining every gold fact; 242 also missed gold. 27 failed solely through exact repetition. 327 rows introduced an absent name. Of 442 missing facts, 0 lacked the subject entirely; the others had that subject somewhere in the predicted subject column.

**Note, segmented:** 336 rows added unsupported facts while retaining every gold fact; 432 also missed gold. 0 failed solely through exact repetition. 713 rows introduced an absent name. Of 531 missing facts, 0 lacked the subject entirely; the others had that subject somewhere in the predicted subject column.

Removing identical copies alone would leave unsupported facts and cannot restore missing ones. The grids do not establish why these errors occurred or which sentence produced them.

## Offline reproduction

From the repository root with retained `runs/ms5b1/out/` and `runs/ms5a/input/manifest.json`. The runner checks the returned summary against `reports/cognition/ms5b1.json`, verifies each return, manifest and regenerated MS5B.1 label panel by SHA-256, and records hashes and per-start/language cells in `ms5b1-audit.json`. Omit `--check` to regenerate both reports.

```sh
PYTHONPATH=.:src .venv/bin/python -m scripts.ms5b1_audit --check
PYTHONPATH=.:src .venv/bin/python -m pytest -q tests/test_ms5b1_audit.py
```
