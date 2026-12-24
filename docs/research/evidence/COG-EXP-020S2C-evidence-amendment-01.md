# S2C · First window verification

Owner: [COG-EXP-020S2C](../record/COG-EXP-020S2C.md)

Amends: [Attempt evidence](COG-EXP-020S2C-evidence.md) · [Report](../../../reports/cognition/COG-EXP-020S2C-report.md#first-window) · [Decision](../record/COG-J-082.md)

Worker `1fadfe48e61944a3dc3d53f5c896dca7a3e4f95b` throughout. In `reports/cognition/COG-EXP-020S2C-window1.json`, losses start at step 610 and advance by 125 per entry. Replay each prefix with `scripts.converge_ms6_s2.decision`. Sum retained steps less 610 per trajectory; subtract each last verified step from its worker stop for discarded tail work. The first interruption’s lost work is separate.

The controller verified all recorded policy decisions, latest Drive receipts, best and latest file digests, parent identity, restored histories, AdamW step counts, finite weights and cyclic cursors. The secondary mirror paused after a transport error; independent controller saves continued. Replication resumed after a successful noninteractive probe. Both attempts released their assignments. The new window requires the same 10M manifests and the step, history and digest at each handoff. A fresh scheduler, renewed first deadline or best-weight rewind would invalidate this continuation.
