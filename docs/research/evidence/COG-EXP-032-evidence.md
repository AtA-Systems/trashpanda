# Channel post-training evidence

Owner: [COG-EXP-032](../record/COG-EXP-032.md) · [Protocol](../../experiments/COG-EXP-032-protocol.md)

## Recovery pilot

25 December 2026, 21:40:31–21:54:43 UTC through release. Source `5151f9e`, seed 42, one Tesla T4, PyTorch 2.14.1+cu130, Transformers 4.57.6, bitsandbytes 0.49.2, Accelerate 1.16.0. [Pilot receipt](../../../reports/cognition/COG-EXP-032-pilot.json) SHA-256 `ffcfbe9549bdab45e7d48bd200f81053355ee088728dbed5044cf60552001838` records the exact plan and source hashes, per-update diagnostics and probe values. Probe order follows `PROBE` in the [runner](../../../scripts/ms8_specialize.py).

| Branch | Step | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| Interrupted and reference | 8 | 6,825,471 each | `d0cb8958d9706d4c310e6157daf0fc75bec67f00b073db5017ee029cfbe19f36` |
| Restored | 16 | 6,825,599 | `a594fff7cc3c4d151b21c404b9713fecf6de39255f1e1536be9f18838a2e143a` |
| Reference | 16 | 6,825,535 | `cff3dcaf5d8fc79c69d9b5d6f1432b237b7f14456c854d8cc7b385a143330bdc` |

Each bundle was retrieved and verified byte for byte off the VM before acknowledging the worker. The restored process received the verified step-eight bytes. After release, recursive comparisons checked types, dictionary keys, scalar values, tensor shapes, dtypes and exact tensor values. The two update traces also matched in order, token counts, objective values and gradient norms. A separate session listing confirmed release. Private checkpoint binaries and storage receipts are not in Git.

## Target attempt 1 — interrupted before training

25 December 2026, 21:58:18–22:03:37 UTC, `f4a2e3a`, Tesla T4, seed 42, unchanged pilot software. During `ms8_nf4.assemble_nf4` the Hub HTTP transfer failed:

```text
requests.exceptions.ChunkedEncodingError: ('Connection broken: IncompleteRead(1840974664 bytes read, 3113872728 more expected)', IncompleteRead(1840974664 bytes read, 3113872728 more expected))
```

The controller's missing checkpoint frame was a consequence, not a restore failure. Verified no deployment header, step record or checkpoint file, zero peak allocated bytes and 278.6488 seconds in the worker. Private log SHA-256 `1ec2b9d4c72138bf39472fb7408767f4e47277bf83fbcd71919abfb822fefdce`. Release recorded and no active session remained. Retry deadline remains 22:58:18 UTC.

## Target attempt 2 — complete

25 December 2026, 22:08:13–22:19:05 UTC through release. Source `c16ee5f`, one Tesla T4, seed 42, same software and original deadline. Fresh fit after more than four minutes of backoff. No pilot checkpoint loaded. The [target receipt](../../../reports/cognition/COG-EXP-032-target.json) (SHA-256 `e3685687bad295c3316fe6e5631bb63ddf81fb2a234e884ef61e16ddab2bd6ac`) gives selected indices, step order, lengths, losses, gradients, probes and all eight archive hashes. Verified the 64 updates and eight retrieved bundles against the plan, with finite weights and optimizer moments. At steps 8 and 16 the selected indices, loss history and trainable tensors also matched the pilot reference. Controller verification completed in 654.28 seconds from the retry start. Zero active assignments after release.

Final step 64: 6,825,983 bytes, SHA-256 `bad5b72efd4e8dd3a0ec2f4f1405da5b65dab41865a63a4a65ba6737dcf36e13`.

## Random control — complete

25 December 2026, 22:19:55–22:29:15 UTC through release. Source `1e00c2a`, one Tesla T4, seed 42, same software, no restart. The [random receipt](../../../reports/cognition/COG-EXP-032-random.json) (SHA-256 `772f760a7425a193b0d746191755fb4a3a8e139fe3ff1fde72da4c11289cc52f`) records all 37 indices, 64 updates and eight bundle hashes. Verified each retrieved checkpoint, finite tensors and optimizer moments. Example order, token counts and all nine stock probe values matched the targeted fit exactly. None of the randomly sampled indices occurred in the targeted set. Verification completed 561.52 seconds after launch. Confirmed zero active assignments after release.

Final step 64: 6,825,983 bytes, SHA-256 `f6eb97684307b47c443c72e013ce2582cd2f0c3515ed11cb58f5de7fa6fb7750`.

## Matched LoRA — complete

25 December 2026, 22:38:05–22:47:54 UTC through release. Source `7f31a53`, one Tesla T4, seed 42, same software, no restart. Verified all eight off-machine bundles, six FP32 trainable tensors, corresponding optimizer moments and 64 finite update records. The [LoRA receipt](../../../reports/cognition/COG-EXP-032-lora.json) (SHA-256 `ebe77e6db595aefc338616a294fdafb6de9cf50a64b4150e3fd0c6cb1f55a2a0`) contains all checkpoint hashes and diagnostic values. Stock probe values, update order and token counts matched the other fits. No channel mask was applied. Verification completed 590.78 seconds after launch. Confirmed zero assignments after release.

Final step 64: 6,828,827 bytes, SHA-256 `5ede57bc082d8da9debebb5a4a3f563b78f034af802350feba9820d6ed1959cc`.
