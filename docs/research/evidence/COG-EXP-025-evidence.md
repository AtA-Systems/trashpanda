# Adapter training receipts

Owner: [COG-EXP-025](../record/COG-EXP-025.md)

## Recovery pilot

Source `653467df0249c5826fcbe2fc83d31f6bbb37f4f4`, seed 42, III, 16 updates. Synthetic input SHA-256 `b394e8343c80f6005803a1317cfef51ec2f73ede9e54515159f237b84e4a4668`. Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6, Accelerate 1.16.0. Each file passed an off-VM publish and read-back check before acknowledgement. The resume process received the interrupted step-eight file by verified digest.

| Process | Update | Training loss | Bytes | Bundle SHA-256 |
| --- | --- | --- | --- | --- |
| interrupt | 8 | 1.55967474 | 4513275 | `9734087ea727a3503743bc6249c2e3c40ee12e9b1c6f29bb6c2cf8316f95b625` |
| resume | 16 | 0.99120826 | 4513467 | `b9fba5926355bf402f3b1320475a84bf835f631a826ddfc28c7d8cd67f9cf477` |
| reference | 8 | 1.55967474 | 4513275 | `9734087ea727a3503743bc6249c2e3c40ee12e9b1c6f29bb6c2cf8316f95b625` |
| reference | 16 | 0.99120826 | 4513275 | `8843e50375734dc112d9c3673a858dfc5f0450cae1b690078c957a845aae8c06` |

Recursive checks compared types, dictionary key order, sequence lengths and scalar values, and required matching tensor shapes, dtypes and exact values. Both steps passed with 290 tensors each. The step-16 archives differ in bytes, not in recovered state. Reproduce from the [protocol](../../experiments/COG-EXP-025-protocol.md); private checkpoint files are not distributed.
