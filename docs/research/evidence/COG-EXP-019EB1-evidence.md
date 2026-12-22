# Bilingual handoff · evidence and offline replay

Owner: [COG-EXP-019EB1](../record/COG-EXP-019EB1.md)

[Report](../../../reports/cognition/COG-EXP-019EB1-report.md) · [Protocol](../../experiments/COG-EXP-019EB1-protocol.md) · [Counts](../../../reports/cognition/COG-EXP-019EB1.json) · [Frozen plan and raw traces](../../../reports/cognition/COG-EXP-019EB1.json.gz) · [Decision](../record/COG-J-064.md)

The [collector](../../../scripts/ms5eb1.py) checked the C.4 reader and frozen language fingerprints and matched each tool to its [W3 selection](../../../reports/cognition/ms5ew3.json). The plan records sources, weights, tokenizer, tokens, all requests and the reader subset. Each start has five blocks: before, anonymous, real, live and after. Before and after use the reader; live uses the tool without the anonymous control's identity translation. The archive contains observations, not checkpoints.

| Record | SHA-256 |
| --- | --- |
| Frozen plan, sorted JSON | `8059d0e2ae1dcc39ee9397c9b021e946a32f7b22da76f1a510a976098fdefcf0` |
| Raw gzip file | `34926090c2c9df17708df3bf30fa748f38762c37d1a8ec130712ce987814ca76` |
| Counts file | `1a62d3f675507ffa1cdd87898dffd2506fcbfc97b6b87e90510b2520d0799ef0` |

In the project Python environment, from the repository root:

```sh
PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m scripts.ms5eb1_report \
  reports/cognition/COG-EXP-019EB1.json.gz reports/cognition/COG-EXP-019EB1.json
```

The [reducer](../../../scripts/ms5eb1_report.py) regenerates the deterministic panel, checks frozen sources and wire custody, verifies source replies and call counts, decodes saved tokens, and compares the reduction with the counts file. It needs the pinned repository dependencies, not a GPU, private controller or model weights. The first reduction additionally checked all 15 individual logs, start and completion receipts; offline replay with hash seed 19 matched. Neither operation generates new neural outputs. A separate trace check paired the two allowed hits with the same reader input and verified both output languages changed for every nonempty contrast.

[Fixture and transport tests](../../../tests/test_ms5eb1.py) use a symbolic policy and a test decoder. Before freeze the decoder stub incorrectly included the input start token, causing the synthetic test to fail. Using the output convention without that token fixed the stub. No production code or score rule changed. Antigravity reviewed the proposed design, not the results. Its suggested checks for the fixed answer vocabulary and anonymous versus real IDs were included. An anonymous failure here would not by itself establish device drift.
