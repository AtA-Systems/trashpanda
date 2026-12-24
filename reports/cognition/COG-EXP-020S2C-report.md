# S2C · Continuation on the original 10M streams

Owner: [COG-EXP-020S2C](../../docs/research/record/COG-EXP-020S2C.md)

## Early stop

**Stopped 24 December 2026, 11:07 UTC. None of the twelve retained trajectories met the original convergence rule.** The [decision](../../docs/research/record/COG-J-085.md) followed the two exploratory diagnostics below. Lower byte losses did not demonstrate the desired semantic behavior. Five readers still had their best loss at the last saved check; all writers were above their best at the minimum rate. Neither a data ceiling nor an architectural limitation is established.

Last retained and best validation bits/byte by seed; checkpoints differ in exposure. Across both windows 99,250 updates beyond the original starts were retained. [Timing, storage and verification](../../docs/research/evidence/COG-EXP-020S2C-evidence-amendment-04.md).

| Component | Seed | Best step | Best | Last saved step | Last saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| EN reader | 11 | 8985 | 3.8385 | 8985 | 3.8385 |
| EN reader | 23 | 8860 | 3.8336 | 8860 | 3.8336 |
| EN reader | 47 | 8735 | 3.8665 | 8735 | 3.8665 |
| ES reader | 11 | 8735 | 3.4551 | 8860 | 3.4558 |
| ES reader | 23 | 8735 | 3.4489 | 8735 | 3.4489 |
| ES reader | 47 | 8860 | 3.4758 | 8860 | 3.4758 |
| EN writer | 11 | 7735 | 1.8963 | 8860 | 1.9327 |
| EN writer | 23 | 7860 | 1.8939 | 8985 | 1.9051 |
| EN writer | 47 | 7985 | 1.8939 | 8860 | 1.9151 |
| ES writer | 11 | 7735 | 1.5872 | 8985 | 1.6291 |
| ES writer | 23 | 7735 | 1.5865 | 8860 | 1.6066 |
| ES writer | 47 | 7735 | 1.5843 | 8985 | 1.6236 |

## Intermediate writers

Both writers produced recognizable words and short phrases but lost the topic. After Maya put an apple in the refrigerator, the English writer continued “out of the” with “first person and lunch”; the Spanish writer continued “de la” with “feria”. Neither recovered the stated location.

| Seed 47 | Selected step | Validation bits/byte | Correct endings | All four swaps correct |
| --- | ---: | ---: | ---: | ---: |
| English | 7985 | 1.89386 | 14/32 | 0/8 |
| Spanish | 7735 | 1.58434 | 15/32 | 0/8 |

For example, the English model preferred London over Paris for both people in both assignments. The Spanish model preferred París throughout. A fixed preference scores 16/32. The small constructed panel gives no evidence of reliable fact tracking. It does not establish a performance ceiling. At 11:03 UTC all six writers were above their best validation loss, between 750 and 1250 validated updates past their best. Training continued unchanged.

[Method and recovery](../../docs/research/evidence/COG-EXP-020S2C-evidence-amendment-03.md). All first draws and margins are in `reports/cognition/COG-EXP-020S2C-writers.json`.

## Intermediate English reader

**No clear semantic gain over initialization on the constructed diagnostic.** At step 8485 the selected English reader (seed 23) got 32 of 108 families entirely correct, versus 19 at step 610 and 33 before training. Negation accounts for 30 of the 32. The untrained reader already performed well on negation, so the rebound need not reflect learned meaning.

Each cell gives correct items out of 108, original-plus-reversal pairs out of 36, and complete families including the rewording out of 36. Each checkpoint used a separately fitted linear readout on frozen features.

| Task | Untrained | Step 610 | Step 8485 |
| --- | --- | --- | --- |
| Who acted | 53 / 1 / 0 | 52 / 0 / 0 | 51 / 2 / 1 |
| Negation | 103 / 33 / 32 | 85 / 23 / 19 | 102 / 34 / 30 |
| Pronoun reference | 55 / 1 / 1 | 52 / 2 / 0 | 51 / 1 / 1 |

Agent and reference item scores did not beat spelling or position controls. The result concerns what this readout recovered from one intermediate checkpoint, not whether all semantic information is absent. [Selection, controls and replay](../../docs/research/evidence/COG-EXP-020S2C-evidence-amendment-02.md)

## First window

**24 December 2026. All 12 trajectories unfinished.** The original clock included downtime. Two T4 assignments consumed 1,184.99 and 18,223.30 seconds including release. The second used the same Tesla T4 hardware class, PyTorch 2.14.1+cu130 and CUDA 13.0. Release occurred after 21,132.17 elapsed seconds, within the 21,600-second allowance. The controller retained 46,875 updates beyond the twelve starts. The final drain discarded 480 additional updates across the twelve incomplete check intervals. No model triggered a rate reduction; all remained at 0.0003.

| Group | Latest steps (11 / 23 / 47) | Latest validation bits/byte (11 / 23 / 47) |
| --- | --- | --- |
| English readers | 4610 / 4485 / 4360 | 4.0455 / 4.0391 / 4.0747 |
| Spanish readers | 4485 / 4485 / 4485 | 3.6762 / 3.6712 / 3.7060 |
| English writers | 4485 / 4610 / 4485 | 1.9758 / 1.9885 / 1.9693 |
| Spanish writers | 4610 / 4485 / 4610 | 1.6667 / 1.6560 / 1.6615 |

These are validation measurements at different exposures, not independent test scores. [Verification](../../docs/research/evidence/COG-EXP-020S2C-evidence-amendment-01.md) · [Extension decision](../../docs/research/record/COG-J-082.md)

## First attempt · interrupted

23 December 2026, 23:16:40–23:36:25 UTC, 1,184.99 seconds including release. One Tesla T4 (15,637,086,208 bytes), PyTorch 2.14.1+cu130, CUDA 13.0. All twelve models started at step 610 on separate streams with three simultaneous GPU work slots. All retained scores improved; no learning rate had changed from 0.0003. **None converged.**

The controller stopped while publishing Spanish writer 23 at step 860 to Drive. The specific underlying API failure was not retained. The GPU was released. There were 17 successful Drive acknowledgements and 18 independently verified controller checkpoints across the run, counting intermediate generations. Six latest states were at 735 and six at 860. Retained progress totals 2,250 additional updates. Progress logs show at least 1,100 further updates not retained, including work awaiting transfer; these must be repeated and are not counted as distinct progress.

[Recovery evidence](../../docs/research/evidence/COG-EXP-020S2C-evidence.md) · [Decision](../../docs/research/record/COG-J-080.md)
