# Driver lookup restored; 30B model transfer blocked

Owner: [COG-EXP-035](../../docs/research/record/COG-EXP-035.md) · [Protocol](../../docs/experiments/COG-EXP-035-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-035-evidence.md)

**The same unprivileged worker failed to query the T4 without an explicit library path and succeeded with it.** The pinned llama.cpp runtime also listed the T4. This supports a library lookup explanation on this host. It does not demonstrate that the model fits.

The model download stopped because a redirect failed validation. The failed worker did not retain its destination. A later controller-side range request reached `us.aws.cdn.hf.co` and returned a GGUF header (HTTP 206). This host was already allowed. Neither the worker’s route nor the integrity of the full file can be inferred from that check. No generation or coding score exists.
