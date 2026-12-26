# Matched curriculum execution evidence

Owner: [COG-EXP-050](../record/COG-EXP-050.md) · [Protocol](../../experiments/COG-EXP-050-protocol.md) · [Report](../../../reports/cognition/COG-EXP-050-report.md)

## Repeated LoRA

[Receipt](../../../reports/cognition/COG-EXP-050-lora-repeat.json). Source `4bdaac9`, one T4, seed 42, first attempt on 26 December 2026, 9:17:15–10:23:41 AM CST through controller replay. Verified pinned 042 LoRA step 256. Load 345.24 s. Two monitoring connections dropped, but the original worker continued uninterrupted. No new session or retry. Confirmed termination and zero assignments. All 50 stream records validated and both isolated grades reproduced independently, including the private digest, 48 prompt identities and 046 input token fingerprint. Full outcomes: 20 format, 18 assertion and 10 runtime failures. Reused the 049 receipt without inference. `python -m scripts.ms8_curriculum_compare lora` found no discordant pairs. Inspected the first diverse public-only success in both arms.

## Diverse copied channels, attempt 1 — interrupted transfer

Source `c73aca0`, one T4, seed 42. On 26 December 2026, 10:25:06–10:29:24 AM CST through release checks, the base model transfer raised `requests.exceptions.ChunkedEncodingError` (2,498,604,541 bytes read, 2,456,242,803 more expected). Private stderr SHA-256 `f77b2753ee9dcebbfd3ba9da23f54f1adce69275e4ade97f093c70ece4fae10b`. No deployment marker, empty private stream, no receipt. Confirmed termination and zero assignments; independently restored the pinned 047 copied step-256 checkpoint on CPU. Eligible for pre-inference recovery only, retaining the 12:25:06 PM CST deadline.

## Diverse copied channels, attempt 2 — complete

[Receipt](../../../reports/cognition/COG-EXP-050-copied-wide.json). Source `fbfd469`, one Tesla T4, seed 42. After the publication backoff, ran 10:39:28–11:31 AM CST on 26 December 2026 through grading; independent controller replay at 11:37 AM CST within the original deadline. Load 406.95 s. Verified the 047 step-256 pin, 50 records, private digest, exact 046 prompt order and token fingerprint, two matching WASI grades and replay. Confirmed termination and zero assignments. Full outcomes: 20 assertions, 18 runtime failures, nine format failures and one pass. `python -m scripts.ms8_curriculum_compare copied` reproduced the primary contrast against 048. Inspected the first diverse public-only success in fixture order because no paired outcome changed. No first answers were regenerated.
