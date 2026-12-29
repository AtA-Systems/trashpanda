# Regional delivery for the 30B placement pilot

Owner: [COG-EXP-036](../research/record/COG-EXP-036.md)

## One delivery change

After the [rejected redirect](../research/evidence/COG-EXP-035-evidence.md), allow an additional direct redirect only from the exact pinned model URL to one through three DNS labels under `cdn.hf.co`. Require HTTPS, standard port, no user information. Log hostnames only, not signed URLs. Keep runtime archive destinations unchanged. Test synthetic allowed and rejected destinations, including deceptive suffixes, before launch. No claim that any specific host caused the preceding failure. Reject other destinations and any mismatch in the frozen file length or SHA-256 before loading.

## Replay and decision

Follow the [driver comparison and invocation](COG-EXP-035-protocol.md) and [original model, checks, interpretation and stop rules](COG-EXP-034-protocol.md). Use `python -m pytest -q tests/test_ms8_gguf*.py` before running. This is recovery attempt two of at most three within the original 01:58:48–02:58:48 UTC window on 26 December 2026. No extension or repeat of completed inference. Preserve unprivileged execution, one T4, seed 42 and the single 16-token maximum request. Distinguish download, placement and generation; never score coding from this test.
