# Incomplete 30B HumanEval evidence

Owner: [COG-EXP-039](../record/COG-EXP-039.md) · [Protocol](../../experiments/COG-EXP-039-protocol.md) · [Report](../../../reports/cognition/COG-EXP-039-report.md)

26 December 2026, 02:59:24–03:06:40 UTC. Source `ad9b5b63d96c2e66ccca2d3e1240f404a6f6d772`, Tesla T4, driver 580.82.07, seed 42. All 164 prompt token sequences checked before generation; panel SHA-256 `e2d3fa69b98df49b682c45cd9218f8b04ecd30649b3be8172041d9567af6aa57`. Only the first record exists. Verified its digest, request against the pinned panel, uncached 151-token input, 157 returned tokens including EOS, and 114.685 s request time. Server startup 171.878 s. Device samples reached 12,100 MiB. Confirmed 579 CUDA weights, 144 packed expert tensors, 11,294.71 MiB model and 192 MiB KV. No physical residency trace.

Replaying `first_trace` from `scripts/ms8_gguf_he.py` on the saved byte range reproduced `ValueError: missing prefill or single-token decode graph`. The worker stopped at `generate` line 171, `first_trace` line 134, `scheduler` line 541. As a post-hoc diagnostic only, passing the entire request segment to `scripts.ms8_gguf.scheduler` returned four splits, 7,332 nodes and embedding sizes of 512, 184, 8 and 8 KiB. The full log had 11 splits and 20,163 nodes. No inference rerun, grading or resume. Controller exit 1, verified session termination and zero active assignments.

Private SHA-256: report `c5f125fd47f0b606c09b4dd6993a05deffa4f893409c1e4136f71529b38f579c`; log `a2abd1f7e173beadec80761cef4f18e14e735fee805e901f29094c1f7d37880b`; first record `e12ce6a071602d9895136758ad8424a93c4521d448f0b882acffa8254220c563`.
