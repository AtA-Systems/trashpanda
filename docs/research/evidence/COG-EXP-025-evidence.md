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

## Fresh fit

Source `81be7c4e13c198fceba6761cb5714a875a5c27ea`, same software and T4 type as the pilot. III, seed 42, synthetic input SHA-256 `cde43054d54261ba5c8f9f31f741d275b9e5b33cf0442b9057271925f21a51ab`. Started from the original checkpoint without pilot state. All eight bundles passed durable read-back, digest, plan and step verification. Each contained 72 finite, nonzero adapter tensors totaling 368,640 parameters.

| Update | Training loss | Bytes | Bundle SHA-256 |
| --- | --- | --- | --- |
| 8 | 1.55967474 | 4513275 | `71b162db68473e2a9d14662d09ba50456f0b1e76a926de3f17e21b10c02fbf9a` |
| 16 | 0.99120826 | 4513275 | `e8250dbbc2da6586508ef2fb7f0ef12347732e8a2f9f5dc0757f5931a935ec60` |
| 24 | 0.77039272 | 4513275 | `83dc20c28ebc3a122ca3c8831e77ef4b7f58b4eb99a1981cb0185f3bf6a1553a` |
| 32 | 0.74475497 | 4513275 | `dbb4fb3b13b9fa9365337142c5e8e555536aeda568cfd75bf8e0d14e6cab7ed4` |
| 40 | 0.31012982 | 4513275 | `9fb66c01816664cd2085d0df832d5a59b6196d282a56b1f7743f1db9507416c0` |
| 48 | 0.19064039 | 4513275 | `0e751a9205832d9e784ca1a4781d900ae3a67210e272d98b8777e5eef0eff6c1` |
| 56 | 0.18803111 | 4513275 | `d6ae367034a11d97a4d5427e537fe9f1566480f722b4b5511fd883c76e665f5a` |
| 64 | 0.15873873 | 4513275 | `a3e4773b4e6a9fba13cc7ab8822d16b4c2ac50c17e66fd80475b5367cde60ff1` |
