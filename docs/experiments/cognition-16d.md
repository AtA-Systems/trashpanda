# 16D · Independent composition (CPU only)

Frozen before scoring, December 19, 2026 (Chicago). Compare complete, independently
trained systems without adaptation. This is a **selection panel for MS4**, not
an independent certification of the selected architecture. Do not select seeds.

| name | encoder | core | decoder |
|---|---:|---:|---:|
| installed | MS2 | MS2 | MS2 |
| fresh | 256 | 256 | 256 |
| compact | 128 | 256 | 64 |
| language | 256 | 256 | 64 |
| reasoning | 128 | 512 | 64 |
| light | 128 | 128 | 64 |
| bridge | 128 | MS2 | 64 |

Bind within each original parent (13100–13102), both languages. Use only terminal
[16A](cognition-16a.md) 3,000, [16B](cognition-16b.md) 5,000 and
[16C](cognition-16c.md) 1,000 update fits. The bridge changes only the core
relative to compact; its installed core has different training history. Fresh vs
language isolates decoder width, language vs compact isolates encoder width.

Draw 128 distinct pairs per task in 16A group order using 16B sampling and seed
160342, excluding all 16A–C scoring facts. Record 16A/B training fact overlap;
the finite one-hop vocabulary precludes claiming unseen training facts. Use
identical ordered worlds for all four language directions. Run canonical input
and output C→C for all, and familiar N→N plus 16B alternate PQ/PF→N for new
codecs. Use `s16b_data.panel_rows` test assignments. Alternate constructions
were withheld from training but reviewed in 16B. Installed codecs support C only.

Primary: both greedy responses exact in meaning and requested form with EOS.
Record paired meaning, form and anchor read plus individual exact with and
without EOS. Compare gains/losses on identical pairs. Weight each task, route
and parent equally; report parent range and task/route weaknesses. Directions
and worlds are correlated, not independent seed replications.

Practical choice rule: prioritize the worst parent's task-and-direction mean N,
requiring mean C within 5 percentage points of installed or better for a comparable
base. Among eligible configurations within 2 points of the best worst-parent N,
prefer fewer deployed bilingual parameters, then higher worst-parent P, then N.
If none qualify, report the shortfall rather than relaxing the rule. P is diagnostic,
not a reading-comprehension pass criterion. Retain all failures.

Reproduction: with `src` and `scripts` on PYTHONPATH, PyTorch CPU FP32, two
threads, MHA fast path off, call `s16d.panel()` once. For each parent, pass its
verified MS2 pack and state dictionaries keyed by `('core', width)` or
`('encoder'|'decoder', width, lang)` to `s16d.models`. Call `s16d.evaluate(groups,
modules)` once per parent, storing results under `parents[str(parent)]` in JSON.
Verify and export counts via `python scripts/s16d_summary.py INPUT.json OUTPUT.csv`.
Keep flags private. No recovery or optimization based on outcomes.
