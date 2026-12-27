# Corrected launch for cumulative scalar removal

Owner: [COG-EXP-060](../research/record/COG-EXP-060.md)

## Scope and reference

This is a separately authorized attempt after the [059 controller failure](../research/evidence/COG-EXP-059-evidence.md). Preserve that ledger, deadline and exhausted attempt. No worker ran in 059 and no partial mask is available. Start from unmodified FP32 Qwen2.5-Coder-0.5B-Instruct and reuse the verified [058 development trace](../research/evidence/COG-EXP-058-evidence.md). No stock rerun, training or test-split inference.

Adopt the full [059 scientific protocol](COG-EXP-059-protocol.md) as frozen at `d69ab34`, including data rights, environment, seed 42, exact token constraints, rollback, ranking, budgets per round, durable checkpoint checks and post-release verification. Use the unchanged [runner](../../scripts/ms8_search59.py), [editor](../../scripts/ms8_prune58.py) and [trace code](../../scripts/ms8_trace58.py). Preserve the 058 ordered answer digest `8ca8472ec40fa747e4ba0d90541842dfb4271c4a8e69527fb5b2fe9924cf64d7` (compact JSON of lists of token IDs). Only full greedy equality across all 120 tasks and 12,067 tokens can bank additional zeros. Report final verified count, not provisional screens or a claimed global maximum. No inference about unseen tasks.

## Corrected allocation and stopping

Require separate session, run directory and durable storage namespace. Before allocation test session routing offline: status and SSH take the session name, while the backend identifier verifies ownership before transfer and targets cleanup. Reject missing, replaced or ambiguous mappings. Require no existing session, the pinned inputs and a successful noninteractive storage round trip before allocating one T4.

One attempt only. Use the earlier of eight hours from the new controller start and 8:00 PM CST on 27 December 2026. Reserve 15 minutes for release and 600 seconds within the work period for final generation and archiving as in 059. No automatic retry, extension or reuse of the earlier allocation. At most 24 rounds. Require at least one complete boundary. After release, verify the full mask history and stored digests, then publish and report separately. On failure preserve evidence and stop; never substitute a partial endpoint. Only a successful nonempty final mask can advance to separately registered held-out verification. The hard campaign cutoff remains 9:17 PM CST on 27 December 2026.
