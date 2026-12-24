# S2C · Intermediate writer diagnostic

Owner: [COG-EXP-020S2C](../record/COG-EXP-020S2C.md)

Amends: [Original evidence](COG-EXP-020S2C-evidence.md) · [Decision](../record/COG-J-084.md)

At 10:44 UTC on 24 December 2026, select the lowest retained validation bits/byte within language before generating anything. For seeds 11/23/47 respectively: English 1.896334/1.893935/1.893856, Spanish 1.587183/1.586455/1.584335. Both selections are seed 47; the English margin is tiny. Pin English step 7985 and Spanish step 7735 by verified receipt. No training changes, additional GPU or human ratings.

From the repository root with the private files as `en.pt` and `es.pt` in `$WRITERS`, run:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m scripts.probe_ms6_s2c_writers "$WRITERS" new.json
```

The first invocation failed before sampling because the attention blocks require 512 positions. Right-pad the input and read only the causal prefix. The first padded run reached its 230-second controller limit without a receipt. The identical seeded restart completed in 777.24 seconds. The corrected runner SHA-256 before sampling was `0333223f40ceb7af30e0211edab3249a45f072a11698f828eb3724b9d18a2408`. Use two CPU threads, float32, math attention and one draw per prompt in source order (seeds 47/48/49 within each language, temperature 0.8, byte tokens only, 160 bytes). Decode UTF-8 with replacement; a cutoff can split a character or sentence.

For each of eight constructed scenarios, score both names before and after swapping two values. Store the correct minus alternative log probability in nats of the entire suffix including leading space and final period, untempered, teacher-forced. Positive means correct. Compare the four margins in order: Ana, Luis, then Ana, Luis after swap. Fixed word preferences yield two of four; require all four positive for a complete scenario. The prompts are related, not independent trials. These writers see text prefixes, not a reader interface. This tests neither translation nor question-answer qualification. No sampled continuation contained an exact 40-byte substring of its corresponding 10M training stream. [Results](../../../reports/cognition/COG-EXP-020S2C-report.md#intermediate-writers).
