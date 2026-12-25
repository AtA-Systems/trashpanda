# Fresh maintenance evaluation evidence

Owner: [COG-EXP-033](../record/COG-EXP-033.md) · [Protocol](../../experiments/COG-EXP-033-protocol.md)

## Stock attempt 1 — interrupted download

25 December 2026, 22:49:31–22:55:58 UTC. Source `5fdf8290094263b616602008b59a1a95ede69fb8`, one Tesla T4, seed 42 requested. The stock C14 load failed in `ms8_nf4.assemble_nf4` during an HTTP transfer before either deployment header or any generation:

```text
requests.exceptions.ChunkedEncodingError: ('Connection broken: IncompleteRead(3227302681 bytes read, 1727544711 more expected)', IncompleteRead(3227302681 bytes read, 1727544711 more expected))
```

Private stderr SHA-256 `a4b32acc2d46f8e9f218f0e5a04f2157da9f2da24fbeb16dea2c8f0d79121ebf`. Output was empty (0 bytes, SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`), with no score. Controller exit 1, zero active assignments and independent empty session listing. A backed-off pre-inference retry is eligible within the original deadline of 26 December 00:19:31 UTC.
