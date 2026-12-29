# Public feedback loader failure

Owner: [COG-EXP-044](../record/COG-EXP-044.md) · [Protocol](../../experiments/COG-EXP-044-protocol.md) · [Report](../../../reports/cognition/COG-EXP-044-report.md)

26 December 2026, 09:51:08–09:57:00 UTC, source `239e0c1`, stock blind, one Tesla T4, seed 42. Prepared 17 prior public failures. Following model assembly the loader’s existing prompt fingerprint called the patched message function on `parcel-units`, plain. `KeyError: ('parcel-units', 'plain')` preceded the deployment probe and generation. Private stderr SHA-256 `9c66a641a671c9aea88fbb8ad445ce5d945bba4241288e334fa48ebb2cc81942`; output zero bytes. Confirmed termination, zero assignments and no remaining session.

CPU reproduction: in a new interpreter enter `scripts.ms8_feedback.revision` for the prepared stock blind panel before importing `scripts.ms8_large`. Invoke its `prompt_fingerprint` with a stub tokenizer. Python binds the modified `messages` during import, while `panel` still returns the original maintenance issues. The first lookup reproduced the exact error before tokenization. The previous tests exercised the revision panel but not this lazy import path. Not a transient transfer error. No retry or score under this protocol.
