# MS5E.0b · Does the encoder preserve enough evidence to decide whether to look up a location?

**22 December 2026 · COG-RQ-019 / 024 · Frozen-language diagnostic only.** [Decision 054](../research/record/COG-J-054.md) · [Prior observation](../../reports/cognition/ms5e0.md) · [Review](../../reports/cognition/ms5e0-review.md). No tool, core, training, runtime change, GPU or qualification panels. Use MS5D-pinned language partners on all three starts, deterministic CPU, two threads, one probe after synthetic tests and input/source freeze. Preserve raw discrete outputs. No redraw, selection, corrective filtering or retry.

## Disposable stimuli

Use the [18B grammar](../../scripts/s18b_data.py) as in E.0, but cross notebook, calculator, blanket and towel with black, yellow, purple and gray. Both components are disjoint from the original diagnostic. Retire all 16 keys after this probe. These are familiar concepts and may repeat training combinations or passages, not held-out test claims. Use all eight rooms in frame order. Keep question-only and passage encoding separate, as in `predict_fields`. Encode each unique question and passage once per start/language, then cross all 16 predicted query records with each predicted premise grid offline. This counts combinations, not independent samples. Preserve all occupied slots, including duplicates. Round-trip through the original codec. No supplied facts replace predicted ones in the lookup diagnostic.

- Single positive and single negative: 16 keys × 8 rooms = 128 each. Diagnostic, outside the location training shape.
- Two records about one item: every ordered pair of distinct positive and negative rooms, **both** statement orders, 896 passages per order. The two-negative control also uses all 896 ordered room pairs; it is outside the two-record training shape. Report same-key and false-support behavior separately.
- Six records: for each key X and room P, take N to be the next room cyclically. Y shares X's object with the next color; Z shares X's color with the next object. Create the following pair, applying one shared six-position shuffle per pair with a sequential `Random(19023)` stream in object, color, room order. Both passages mention exactly X, Y and Z. Neither room, number of negatives, length, key presence nor word bag identifies which item is supported. Verify equal token bags in both languages. The unrelated contradiction Z is the existing broad training pattern, not a proposed conflict policy.

| Member | X | Y | Z |
|---|---|---|---|
| First | +P, −N | −P, −N | +P, −P |
| Edited | −P, −N | +P, −N | +P, −P |

For each of 128 pairs, both X and Y must switch correctly between a supported room and missing under direct lookup (four answers jointly). Neither is answerable from key mention alone. Retain conflict checks and 13 unmentioned queries per passage separately. These paired interventions are distinct from the fixed single-item two-record comparisons.

## Decision rule

For **each** start and language require 16/16 exact query records and **all** 896/896 exact premise multisets and all crossed lookups in **each** two-record positive/negative order. A single miss blocks declaring this boundary lossless. Separately require all 128/128 exact six-record pairs and all four X/Y lookup outcomes per pair for the proposed mention-control boundary. Report all failures even if they leave the symbolic answer unchanged. A pass on simpler shapes cannot compensate for failure of the mention control; stop for design review before any tool training. Singleton and standalone two-negative observations do not gate. These are conservative feasibility criteria, not proposed task-performance thresholds. A failed check does not establish impossibility. A pass does not establish learned tool use or generalization.

Classify errors by exact grid multiset, active count, retention of every gold fact, duplicate extras, different well-typed extras, malformed extras and incorrect lookup. Count false room support separately for unmentioned keys and for mentioned keys with only negative evidence. Check the direct oracle against independent expected answers from the design. Verify unchanged weights and exact offline reduction. Never perform additional scoring to regenerate a report.
