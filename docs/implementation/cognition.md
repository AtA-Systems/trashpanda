# Latent cognition v1 contracts

This experimental CPU FP32 interface is distinct from the existing Qwen causal LM.
`trashpanda.cognition.config.v1` and `trashpanda.cognition.interface.v1` reject
unknown versions/keys. See `examples/latent-core-tiny.json` for resolved defaults.

Text is tokenized only inside an encoder or decoder. Between components the
wire carries finite floating `[batch, slots, width]` tensors and boolean
`[batch, slots]` masks (true means valid). Input and answer require at least one
valid slot per example; empty memory has an entirely false mask. Invalid
positions are zeroed before use. Each output slot uses non-affine LayerNorm
(epsilon `1e-5`, constant vectors give zero). Retrieval cosine keys use L2
normalization (epsilon `1e-8`, a zero vector stays zero and retrieves nothing).
The tiny wire is 8 input, 8 answer and 2 × 8 retrieval slots of width 32;
research uses 32, 32 and 4 × 32 slots of width 256. Core working-state width
and slot count are private; changing width requires a declared boundary adapter.
Compatibility checks role, exact wire and frozen anchor plus language and
expected tokenizer identity for linguistic modules; shape alone is insufficient.

Initialize fresh working slots per episode. Each step updates state and emits
answer, query, read and halt probabilities, and a candidate write tensor.
On halt, finish before considering read. Otherwise read at most once if another
step is allowed; retrieved slots are consumed on the next iteration only. Fixed
depth ignores learned halt and finishes at its declared depth. Adaptive mode
reports `budget_exhausted` when the cap is reached without halting. Finished
examples do not update or read while other examples continue. Writes can only
be emitted as typed proposals and committed after successful completion and
decoding, never on exhaustion. Trace metadata excludes private state tensors.
