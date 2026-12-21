# MS4 · A working bilingual reader, within a restricted domain

**21 December 2026 · Accepted for progression to [MS5](../ms5.md).** This is a change in what we accept for progression, not a new experimental result. The [original objective](../../roadmap/modular-cognition.md#ms4-first-useful-model--bilingual-reading-comprehension) required ordinary passages and independently phrased questions without teaching a template. We did not establish that.

## What worked

[17D](COG-EXP-017D.md) trained five components separately. Each language encoder reads three location statements and a question. A shared learned core uses explicit object and color equality features and emits one of eight rooms, missing evidence or conflict. Both answer decoders use that same result. The whole system has 658,519 parameters. It inherited the shape of the MS3 interface, not the meaning of its slots or the Bridge checkpoints.

The [controlled results](../../../reports/cognition/17.md) include evidence changes and held combinations. A deterministic rule on the same predicted fields matched the learned solution. [17E](COG-EXP-017E.md) exercised the interactive path: four fixed cases per input language across three starts, 24 calls, both outputs correct on all 24. That is eight example inputs, not 24 independent passages. A vocabulary or format rejection is not an honest answer that the passage lacks evidence.

## Why move on?

[MS2](COG-MS-002-Results.md) established some successful swaps, not reliable first attempts. [MS3](COG-J-033.md) demonstrated independent scaling and composition, not robust alternate wording. Those limitations inform our expectations, but do not establish the cause of the later failures. The [18 series](../evidence/18z.md) made the wording gap measurable. It did not turn the specialist into a general reader.

A second specialist for schedules could be useful, but would not by itself show that the **same language components** serve two different cores. We chose to investigate that question next rather than make more domains a prerequisite. [Decision and alternatives](COG-J-040.md).

## What stays open

Keep 17E open. To claim natural reading, freeze a candidate before independent authors write unseen passages and questions. Test decisive and irrelevant edits, unsupported questions and both decoder outputs from one pass. Count in-scope rejections and false refusals, judge meaning blind and report each route and start. No such panel was run. No earlier numerical target has been met by reinterpretation.
