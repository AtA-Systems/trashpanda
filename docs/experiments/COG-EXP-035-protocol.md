# Can explicit driver lookup restore the 30B placement test?

Owner: [COG-EXP-035](../research/record/COG-EXP-035.md)

## Change and decision

After the [GPU query failure](../research/evidence/COG-EXP-034-evidence.md), compare the same device query in one unprivileged process with a clean environment and then with explicit driver directories. Accept only baseline success or exit 12. Require the second query to succeed and, when both succeed, the device UUID to agree. Record both outcomes. A change from 12 to success supports a search-path explanation on this host, not necessarily on the prior host. Stop on missing or untrusted libraries. Check root ownership and absence of group or world write permission on the selected files and ancestors. Search `/usr/lib64-nvidia`, `/usr/local/nvidia/lib64`, then `/usr/lib/x86_64-linux-gnu` for NVML and the CUDA driver. Append those directories after the pinned runtime directory for the server; no inherited library path.

## Unchanged controls

Use the [original placement protocol](COG-EXP-034-protocol.md) for model, archives, hardware, input, seed, context, parser, interpretation, evidence and stop rules. Replace only the entry point with `python -I scripts/ms8_gguf_driver.py --run runs/driver-private` and include `tests/test_ms8_gguf_driver.py` in the original checks. No CPU offload, no coding score, no generated code execution. Keep the original 01:58:48–02:58:48 UTC window on 26 December 2026, including release. Count this as the first recovery attempt toward the original three-retry ceiling; any further retry requires transient pre-inference failure, verified release, separate publication and backoff. Never repeat a completed request.
