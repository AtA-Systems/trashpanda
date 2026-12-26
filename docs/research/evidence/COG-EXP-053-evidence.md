# Direct-edit pilot checks

Owner: [COG-EXP-053](../record/COG-EXP-053.md)

[Protocol](../../experiments/COG-EXP-053-protocol.md) · [Report](../../../reports/cognition/COG-EXP-053-report.md) · [Numeric receipt](../../../reports/cognition/COG-EXP-053-pilot.json)

Source `778363e`, 26 December 2026, 1:05:51–1:08:00 PM CST through release, verified at 1:15 PM CST. One Tesla T4, seed 42, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. Single attempt. Successful noninteractive storage probe before allocation. All four step-two components were acknowledged only after a verified off-machine round trip. No restart of the VM. Zero sessions and zero assignments confirmed.

The controller checked all four SHA-256 values against both archived files and durable receipts. CPU validation reconstructed the selected coordinates and all optimizer records from the four shards, matched their structured digest, and checked the two loss histories, identity and coverage records. Gradient tolerances, physical writes and final state comparisons were verified on the worker, not independently recomputed on CPU. The published receipt contains no checkpoint values or private storage identifiers.
