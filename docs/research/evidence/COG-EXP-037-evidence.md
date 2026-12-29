# Direct completion evidence

Owner: [COG-EXP-037](../record/COG-EXP-037.md) · [Protocol](../../experiments/COG-EXP-037-protocol.md) · [Report](../../../reports/cognition/COG-EXP-037-report.md)

26 December 2026, 02:29:41–02:36:55 UTC, source `4b3d54abaddc11fca8be5e6a2e7d4965898b22d8`. One Tesla T4, compute capability 7.5, driver 580.82.07, 15,360 MiB total, 14,913 MiB initially free. Initial query exit 12, trusted driver path successful. Regional delivery via `us.gcp.cdn.hf.co`. Verified pinned metadata, server options, seed 42, exact 21 IDs, greedy 16-token limit, no prompt cache hit, six returned tokens including EOS and no truncation. The response matched the requested five English number words in order after trimming and lowercasing. No repeated generation. Exit 0, release and zero remaining assignments confirmed.

Reparsed private server log and request segment separately. The 579 weight assignments included 144 packed expert tensors. CUDA0 model 11,294.71 MiB, FP16 KV 192 MiB for 2,048 cells. Two request splits, 3,666 nodes on CUDA0, 168 and 8 KiB embedding outputs for prefill and decode. Confirmed expert operations, KV writes, attention and output projection via the registered parser. Recomputed device peak 12,088 MiB and server host high-water mark 1,408,636 KiB from 1,488 samples. Server startup 172.213 s, request wall time 106.032 s. Runtime timings: 86,366.278 ms prompt and 19,660.786 ms prediction, 0.2543 reported decode tokens/s (five intervals). No physical transfer trace.

Private SHA-256: report `ca0178ae83917d2d3dc99d4052c53d49ff99e3647cbae175206117f6438aca9d`, server log `bb021188b38af6a5e65b072b115d7ce2d49555f7ba053d316ecaba9a1a228610`, response content `bb1262c1cf29a3e8785c91295f20c7e6b596ac739c3ac6052f2f023f2b3d72b6`.
