# Try the experimental latent core offline

This is not the Qwen3 `cognitive-core` recipe. It connects separate English and
Spanish encoders and decoders to a tokenizer-free recurrent transformer through
masked, normalized tensors. It uses no downloaded model, network service or
remote code. Tiny is a wiring check, not evidence of accuracy or general
language ability. See the [wire contract](implementation/cognition.md) and the
[research protocol and status](experiments/latent-core-protocol.md).

```sh
uv run trashpanda cognition show-config --recipe latent-core-tiny
uv run trashpanda cognition prepare --recipe latent-core-tiny --output work/data
uv run trashpanda cognition train --recipe latent-core-tiny --data work/data --output work/train --max-updates 2
uv run trashpanda cognition train --resume work/train/boundary-00-00002
uv run trashpanda cognition evaluate --checkpoint work/train/boundary-11-00000 --data work/data --output work/report --split test
uv run trashpanda cognition export --checkpoint work/train/boundary-11-00000 --output work/bundle --include-synthetic-memory
mv work/bundle work/relocated
uv run trashpanda provenance verify work/relocated
```

`prepare` and new `train` accept a strict JSON `--config FILE`; they must agree
on the wire and seed. A full tiny run uses 44 AdamW updates (4 per stage/module,
batch 4, microbatch 2) on FP32 CPU. Selection uses validation loss, ties going
to the earliest update. `--stage NAME` runs only the active stage and requires
`--resume` at its precursor boundary for non-anchor stages. `--max-updates N`
sets an absolute ceiling for the active stage; a lower ceiling never undoes
updates. `--resume` cannot be mixed with `--recipe`, `--config` or `--data`.
Resume loads the original dataset path and checks its contents before an update.
Training stops on an optimizer boundary for SIGINT/SIGTERM; not mid-microbatch.
Resume from the last directory whose `provenance-manifest.json` verifies, not a
partially published directory. Use a fresh `--output` for a fork or a retry
that would otherwise reuse an incomplete boundary name.

Write `work/episodes.jsonl` (one JSON object per line):

```jsonl
{"session_id":"demo","episode_id":"observe","as_of":1,"input_language":"en","output_language":"en","text":"observe key e0 value v2"}
{"session_id":"demo","episode_id":"recall","as_of":2,"input_language":"es","output_language":"en","text":"recuerda clave e0"}
```

```sh
uv run trashpanda cognition run --bundle work/relocated --input work/episodes.jsonl --output work/answers.jsonl --memory work/session --depth 2
```

Omit `--depth` for learned adaptive execution. Each record reports status,
answer (or null), iterations, reads, consulted record IDs and write IDs. Bad
inputs, over-capacity examples and extra fields (including gold labels) fail
before mutation. Tiny can legitimately exhaust its reasoning or decode budget;
this is not considered a successful write. `--swap core`, `--swap encoder` and
`--swap decoder` select one bundled replacement; replacements for language
support English only. To retry a committed episode, submit the identical
request; changing its text, swap/depth or timestamp causes rejection. The
journal also pins the model modules, anchor and resolved execution config;
changing those requires a fresh memory directory, even if the base snapshot
matches. Relocating the same bundle does not invalidate replay. Older journals
without an execution identity are rejected rather than trusting cached answers.

The bundle is read-only. Without `--memory`, inference cannot write episodes.
With it, `committed.json` is a private, local snapshot and replay journal. A
successful grounded observation can persist; model-generated text is not
promoted to fact. Sessions cannot see each other's episodic records. Keep
this directory private, and put `--output` outside it so episode output cannot
overwrite the snapshot or replay journal. Exporting without `--include-synthetic-memory`
requires the exact `snapshot.json` in the external memory directory if the
bundle declares memory. Private snapshots cannot be embedded with that flag.
Hashes/references are not anonymization, trust, rights or quality certification.
Use trusted checkpoint directories only; portable inference uses safetensors.
