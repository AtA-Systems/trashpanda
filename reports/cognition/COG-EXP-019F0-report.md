# MS5F.0a · The current turn lost distinctions before the core

Owner: [COG-EXP-019F0](../../docs/research/record/COG-EXP-019F0.md)

**Both language gates failed.** All 54 supplied room/status responses decoded exactly. None of the 48 fragments reached the core interface with exactly the overt information. Even the four complete location questions passed only in Spanish 18002. No conversation core was trained or tested.

## Results

Exact canonical query records (including masks) and supplied answer token arrays. The last column counts equal-wire pairs within full, plain and repair groups, respectively. Four strings make six unordered pairs per group. English and Spanish use the same meanings. These repeated items are not independent samples.

| Start | Language | Full /4 | Plain /4 | Repair /4 | Answers /9 | Equal pairs F/P/R |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 18001 | EN | 0 | 0 | 0 | 9 | 0/1/3 |
| 18001 | ES | 0 | 0 | 0 | 9 | 0/0/0 |
| 18002 | EN | 0 | 0 | 0 | 9 | 0/0/1 |
| 18002 | ES | 4 | 0 | 0 | 9 | 0/1/0 |
| 18003 | EN | 0 | 0 | 0 | 9 | 0/6/2 |
| 18003 | ES | 0 | 0 | 0 | 9 | 3/3/3 |

The paired EN/ES event wires matched on 0, 0 and 2 of 12 utterances respectively. Neither match was correct. The diagnostic used the [fixed wording and gates](../../docs/experiments/COG-EXP-019F0-protocol.md); no paraphrase was substituted.

## What the core could not recover

**Spanish 18002** got every opener right. After “¿Dónde está la libreta negra?”, compare “¿Y la libreta?” with “¿Y la manta?”. Under the convention these select the black notebook and black blanket. Both fragments produced only the predicate `give`, with every other field empty. Their input tokens differ, but their canonical values and masks are identical. A deterministic core starting from the same state cannot answer both correctly when the objects occupy different rooms. This is a counterexample derived from the isolated turns, not a live dialogue.

**English 18001** lost a different distinction. “And the black one?” and “And the yellow one?” gave different raw agent values (`black` and `Pilar`) but neither had a predicate. The codec erased both records. In **English 18003**, all four plain fragments already had the same raw record: `give` alone.

There were 23 within-group equal pairs across five cells, including 11 plain pairs. By contrast, **Spanish 18001** had no within-group collision, yet failed the contract: the four full questions preserved the object and color under `give` instead of `at`. Incorrect semantics and irreversible loss are different findings. The screen does not establish that all errors are unrecoverable.

## Why the full-question result matters

The [EB1 diagnostic](COG-EXP-019EB1-report.md) used “Which room contains the black notebook?” / “¿En qué cuarto está la libreta negra?”. F.0a used “Where is the black notebook?” / “¿Dónde está la libreta negra?”. The saved partner fingerprints, labels and tokenizer match. The earlier success was not a guarantee for a different question frame. This is not a controlled wording intervention: F.0a used blank facts and the default Torch attention fast-path setting, whereas EB1 explicitly disabled that fast path. Do not attribute the difference solely to wording or to a particular internal mechanism.

## Execution

One local CPU collection on 22 December 2026, 3:08:43–3:08:47 PM CST (Chicago). Intel Core i9-10900KF, two CPU threads, one interop thread, deterministic scalar FP32, Python 3.12.3, Torch 2.15.0+cpu, tokenizers 0.23.3. Matched starts 18001–18003, no sampling. Controller elapsed 4.445 s of 300 through saving; the portable timer reads 4.443 s before writing. No retries, substitutions, GPU, scene assignments, trained core calls or fitting. F.0b and F.1 did not run. [Evidence and replay](../../docs/research/evidence/COG-EXP-019F0-evidence.md).
