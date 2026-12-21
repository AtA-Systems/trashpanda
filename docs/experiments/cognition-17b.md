# 17B · Can independent decoders recover unfamiliar content?

**Draft for review. Not a run authorization.** This is an oracle-input feasibility
study, independent of [17A](cognition-17a.md). A known answer is supplied through
32 × 256 slots. No passage, question, encoder, reasoning core, retrieval table,
external pointer or cross-language decoder state. Success is not comprehension.

## What the interface must distinguish

| Payload | EN output | ES output | Required operation |
|---|---|---|---|
| Literal name | Marisol | Marisol | Preserve spelling, including case |
| Library concept | The library | La biblioteca | Render a known concept |
| Repair reason | For repairs | Por reparaciones | Render a known reason |
| Insufficient evidence | Not specified | No se especifica | Express a supplied status |
| Conflicting evidence | Conflicting evidence | Información contradictoria | Distinguish supplied statuses |

Examples specify short answer strings, not training or final records. The
reader must eventually **infer** the status; this pilot only tests its transport.
Do not treat spelling preservation as translation of a previously unseen word.

## Minimal two-arm pilot

The historical 16C target repeats one class embedding in every slot. It has no
class for an arbitrary new name. Document that limitation rather than scoring
an incompatible vocabulary as a failed model. Instead train two equally sized
fresh decoder pairs with the **same expanded output alphabet**:

1. **Class-only negative control.** Keep type and concept/status IDs. Map every
   name to the same literal-class header. Supply no spelling or length. Report
   the exact-match ceiling for equally weighted distinct names (at most 1/N).
2. **Typed spelling slots.** Same header plus one slot per character, carrying
   the character and its index. Do not include translated surface forms for
   concepts. Feed exactly the same tensor and mask to both output languages.

Proposed local schema v1: slot 0 holds one type (`literal`, `concept`, `status`)
and, when applicable, a language-independent ID. Reserve dimensions 0–7 for
types, 8–39 for IDs, 40–135 for a fixed alphabet and 136–167 for position.
Use one-hot fields, normalize each valid slot to unit length and zero masked
slots. For literal strings use indices 1–16; no global entity IDs. Leave spare
slots and dimensions zero. Check tensor shape, normalization, masks and an
independent deterministic inverse before training. Without position features,
cross-attention cannot distinguish permutations of the same letters. This is
an experimental schema, not a change to the shared production contract.

**Important departure from 16C:** the current decoder allows eight output
tokens including EOS. Use a study-local character tokenizer and 32 output
positions including EOS in *both* arms. Do not change the existing decoder's
limits in place. Keep width 64, four heads, one pre-norm block, FFN 256,
learned answer adapter and zero dropout. No constrained vocabulary beyond
suppressing padding and starts at generation. Recount parameters; these are
not the original 88K checkpoints. Character-level copying avoids an accidental
whole-name vocabulary. Test subwords later only if warranted.

## Fixtures and isolation

- Freeze a Unicode NFC alphabet (at most 96 characters) covering English and
  Spanish letters, case, accents, spaces and required punctuation. Specify
  allowed name characters separately. Check every evaluated character occurs
  during training in both languages. Reject unknowns and truncation. Hold out
  **strings**, not characters. Include no personal data.
- Seed 170242. Generate 4,096 training, 256 validation and 512 final invented
  names, length 4–12. Add 128 final length 13–16 names as a separate length
  challenge. Keep case-folded and near-duplicate families within split. Include
  held-out same-length minimal pairs (one internal letter changed), reordered
  letters and accented names. Balance lengths and report each subset. Freeze
  generator, manifests, alphabet, IDs and split hashes first.
- Freeze eight common concepts, four reasons and two statuses with bilingual
  reference strings. Every ID occurs in training. These are retention checks,
  not held-out semantic classes. Distinct meanings must not share the same
  target string in either language. No names in the lookup lexicon.
- For each language and three starts use the same initialization across arms:
  seed 1702000 + 10 × start index + language index (EN 0, ES 1). Independent
  optimization, no shared trainable weights. Twelve fits in total. Each of
  2,000 proposed steps uses 24 names, six concepts/reasons and both statuses,
  matched across arms. Per-example mean character cross-entropy incl. EOS,
  FP32 AdamW 0.0003, decay 0.01, clip 1. Validate every 200 steps. Record
  counted work, learning curves, norms, wall time and peak memory. No automatic
  extension. Review before one separately approved final scoring pass.

## Decisions

Primary: greedy exact string with EOS on unseen **in-range** names, per decoder,
per start and both languages correct together. Report character edit distance,
termination, case/diacritic errors, accuracy by length, known-concept and status
accuracy separately. For letter changes and permutations require both outputs
correct. Ablate spelling slots at evaluation and compare to class-only control;
a high no-payload score requires a leakage investigation. Report long names
separately, not pooled to set the outcome.

Treat 80% in-range exact per language as an exploratory target, not authorization
to scale. If the inverse fails, fix the schema before model training. If the
inverse works but copying fails, examine order, length and EOS errors before
proposing more capacity or another channel. If copying succeeds, the next
question is whether independently trained components can **produce** those slots
from a passage and retain them through reasoning. No claim that MS2 weights
already understand the schema. Defer unconstrained latents, external tables,
full reading tasks and any permanent interface change pending review.

## Execution freeze · December 19, 2026 (Chicago)

Authorized within one shared four-hour T4 pool with exploratory 17A. First
allocation capped at one hour; debit through confirmed release, including
setup and checkpoint time. Use all 2,000 updates as specified. Validation every
200, resumable saves at 200 and every 400 thereafter. Pilot data are disposable.
After validation integrity review, score all twelve terminal fits once on CPU,
regardless of accuracy; no model selection. Retain the final two generations.

From the repository root with `src` and `scripts` on PYTHONPATH, compile using
`python scripts/s17b_prepare.py PATH`. Supply as `prepared.pt` to the 16B worker
contract with `scripts/run_s17b.py`, study `s17b`, and an empty torch-saved dict
as `parents.pt` (no parent weights needed). `s17b_eval.final(load)` takes a
verified CPU state-dict reader keyed by start, language and arm. Fixture hashes,
character coverage and inverse checks are in `tests/test_s17b_data.py`.
