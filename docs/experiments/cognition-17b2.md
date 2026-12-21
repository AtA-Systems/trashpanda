# 17B2 · Does exposure to longer strings improve spelling transfer?

Prospective contrast, not a test of passage understanding. Use [17B](cognition-17b.md)
character decoders and typed oracle slots for **both** conditions. Only length
exposure changes. Do not add a second channel, a dictionary or a wider model.

- Seed 170252, new invented names excluding all 17B fixture families (including
  deletion shadows, accent folding and anagrams). Hold out 192 validation and
  384 test strings in each of two ranges: 4–12 and 13–16. The latter is an
  unseen length range **only for short**; neither arm sees the test identities.
- Both arms see 3,072 identical short names. Every fourth literal is instead
  drawn from an additional 1,024 short names or 1,024 longer names, respectively.
  Align example count, shuffled positions and known targets, not character count.
- Three paired starts × EN/ES × short/wide. Reuse the 17B initialization seeds,
  not trained weights. Same 2,000 updates, fixed-size batches, FP32 optimizer,
  loss, training-work count convention and checkpoint cadence. One T4 at most
  one hour from the separate 18-hour campaign. No score-dependent extensions.
- Validate every 200 updates. After integrity review, one CPU final on all fits.
  Primary: paired wide minus short exact-with-EOS on long strings. Report short
  retention, premature EOS, prefix and edit accuracy, known concepts/statuses,
  decoder joint correctness, length breakdown and spelling ablation. Distinguish
  input position exposure from target length effects: they change together.
  Record limitations and proceed to grounding rather than chasing edge lengths.

With `PYTHONPATH=.:src:scripts` run `python scripts/run_s17b2.py --prepare DIR`.
Supply `stream.pt` as `prepared.pt` and `empty.pt` as `parents.pt` to the 16B
worker contract under study `s17b2`. Invoke the same script without arguments.
`s17b2_eval.final(load)` accepts a verified state-dict callback by fit key.
