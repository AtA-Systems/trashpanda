# Cumulative removal search: no model result

Owner: [COG-EXP-059](../../docs/research/record/COG-EXP-059.md)

[Protocol](../../docs/experiments/COG-EXP-059-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-059-evidence.md)

The controller requested a T4 and observed a ready session, then supplied the backend endpoint identifier rather than the session name to the status command. The lookup failed before code transfer. The controller released the session.

The search worker never loaded the model, screened a group or wrote a checkpoint. **The removable parameter count is unknown, not zero.** The [058 development score](COG-EXP-058-report.md) remains a stock-only baseline. No held-out inference occurred.

The one-attempt protocol is exhausted. A future controller must distinguish session names for status and SSH from endpoint identifiers used to verify ownership. Check the mapping offline before allocation. No retry or partial result was used.
