# Paired channel-removal verification

Owner: [COG-EXP-052](../record/COG-EXP-052.md)

[Protocol](../../experiments/COG-EXP-052-protocol.md) · [Receipt](../../../reports/cognition/COG-EXP-052-paired.json) · [Report](../../../reports/cognition/COG-EXP-052-report.md)

Source `52c12d1`, 26 December 2026, 12:58–1:00 PM CST, first attempt, seed 42. One Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. Load 29.16 s of 55.39 s worker time, peak allocated 3.47 GiB. No retry. Controller confirmed termination, zero assignments and zero usage rate before grading.

The six-record private stream was 10,601,902 bytes. CPU replay with one thread returned a byte-identical receipt. An independent check decoded the 17 score matrices, normalized and sorted per layer with stable Python ordering, regenerated both index lists and checked the private digest and all measured values. All 45 stock reference losses matched exactly after each of two rollbacks. The report uses paired issue means, not 24 independent trials. No generated answers, training updates or inference accuracy claims.
