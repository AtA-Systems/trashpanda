# Can one T4 advance 18 independent readers faster without sharing gradients?

**COG-EXP-018ZB · MS4 · Reported**

On synthetic dummy inputs, 18 independent CUDA graphs on separate streams reached a median **72.55 single-model updates/s**, versus **52.28** for the serial graph trio and **21.18** for the initial eager trio. Simply keeping all 18 models resident did not help. The fastest recipe cleared the 10% threshold for an integrated pilot. Busy time is not arithmetic occupancy, and these windows omit validation and checkpoint transfers.

This page indexes the engineering benchmark **before** [18Z training](COG-EXP-018Z.md), not a second reading study. No language accuracy was measured.

[Evidence and checks](../evidence/18z.md) · [Measurements](../../../reports/cognition/18z-t4-benchmark.md) · [Decision](COG-J-037.md) · [Findings](../findings.md)
