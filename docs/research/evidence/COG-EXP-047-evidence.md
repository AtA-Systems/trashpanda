# Diverse continuation evidence

Owner: [COG-EXP-047](../record/COG-EXP-047.md) · [Protocol](../../experiments/COG-EXP-047-protocol.md) · [Report](../../../reports/cognition/COG-EXP-047-report.md)

## Copied attempt 1 — interrupted base-weight transfer

26 December 2026, 6:22:52–6:30:00 AM CST, source `f37f8f0`, one Tesla T4, seed 42. The worker plan matched the controller and registered sources. The model download raised `requests.exceptions.ChunkedEncodingError` (3,817,430,530 bytes read, 1,168,780,750 more expected). The controller then received no checkpoint frame. Worker elapsed 385.70 s, reported zero peak allocated bytes; no deployment, update or new bundle. Private training log SHA-256 `5d6c7a8f7cb465972b317b4e4a271bf035b5bd5da0f3a0fa1f84b33331305e0a`. Verified release, zero assignments and independent restoration of the pinned step-64 parent and loss history. Original deadline 7:22:52 AM CST retained.

## Copied attempt 2 — complete

[Receipt](../../../reports/cognition/COG-EXP-047-copied.json). After more than seven minutes of backoff, ran 6:38:05–6:50:51 AM CST on 26 December 2026 within the first deadline. One T4, worker 725.80 s, peak allocated 10.24 GiB, 768.99 s through verification. Confirmed release and no assignments. Restored all three off-machine bundles; verified plan, parent loss prefix, indices, optimizer cursors, tensor shapes, nonzero trainables and diagnostic continuity. Stock and step-64 diagnostics reproduced 042 exactly. New 192 examples totaled 58,572 input positions and 15,264 targets. Paired differences in fixture order average both leads before subtracting the [042 step-256 control](../../../reports/cognition/COG-EXP-042-copied.json), up to floating-point rounding.

## LoRA attempt 1 — interrupted base-weight transfer

26 December 2026, 6:56:11–7:00:13 AM CST, source `479d0d0`, one Tesla T4, seed 42. Worker and controller plans matched registered sources. `requests.exceptions.ChunkedEncodingError` (3,359,146,711 bytes read, 1,595,700,633 more expected) left the controller without a checkpoint frame. Worker elapsed 201.85 s, zero peak allocated bytes, no deployment or update. Private log SHA-256 `80161514734ecc0e58f6c32ec18320535b0030e86d8cc0470903281c36214b5b`. Verified release, zero assignments, no new bundle and successful independent restore of the pinned LoRA step-64 parent with all 64 losses. Original deadline remains 7:56:11 AM CST.

## LoRA attempt 2 — complete

[Receipt](../../../reports/cognition/COG-EXP-047-lora.json). After more than seven minutes of backoff, ran 7:07:57–7:19:48 AM CST on 26 December 2026 within the original deadline. One T4, worker 669.87 s, peak allocated 10.24 GiB, 715.36 s through verification. Confirmed release and zero assignments. Restored all three bundles, checking plan, parent history, optimizer cursors, indices, shapes, nonzero trainables and diagnostic continuity. All 192 length pairs matched copied exactly. Stock and starting diagnostics matched [042 LoRA](../../../reports/cognition/COG-EXP-042-lora.json) exactly. Computed issue differences against its step-256 validation panel as for copied.
