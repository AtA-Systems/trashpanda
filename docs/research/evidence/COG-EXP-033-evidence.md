# Fresh maintenance evaluation evidence

Owner: [COG-EXP-033](../record/COG-EXP-033.md) · [Protocol](../../experiments/COG-EXP-033-protocol.md)

## Stock attempt 1 — interrupted download

25 December 2026, 22:49:31–22:55:58 UTC. Source `5fdf8290094263b616602008b59a1a95ede69fb8`, one Tesla T4, seed 42 requested. The stock C14 load failed in `ms8_nf4.assemble_nf4` during an HTTP transfer before either deployment header or any generation:

```text
requests.exceptions.ChunkedEncodingError: ('Connection broken: IncompleteRead(3227302681 bytes read, 1727544711 more expected)', IncompleteRead(3227302681 bytes read, 1727544711 more expected))
```

Private stderr SHA-256 `a4b32acc2d46f8e9f218f0e5a04f2157da9f2da24fbeb16dea2c8f0d79121ebf`. Output was empty (0 bytes, SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`), with no score. Controller exit 1, zero active assignments and independent empty session listing. A backed-off pre-inference retry is eligible within the original deadline of 26 December 00:19:31 UTC.

## Stock attempt 2 — complete

25 December 2026, 22:57:59–23:22:38 UTC, source `8cf5c47`, seed 42, one Tesla T4. Fresh transfer after 121 seconds of backoff inside the original deadline. Exit 0, zero assignments after release. Checked response digests, token counts and stop flags for all 24 requests and 15 repairs. Independent WASI grading and score replay matched byte for byte, including two combined-suite timeouts.

- [Receipt](../../../reports/cognition/COG-EXP-033-stock.jsonl) SHA-256 `f79e12316e8fb91356bd3084dd808e3f8f9fef543fa5f68d4b5d057c0daa40ed`.
- [Deployment](../../../reports/cognition/COG-EXP-033-stock-deployment.json) SHA-256 `60636147be2ef90b17e4b8cb65916bd8d9d825aa49bfdd6e087e7189ebd5d9cc`.
- Private transcript SHA-256 `f04e485142cd3f169a99f1e33a3a30a1909611bae2902be745e5a465a39b0ad9`.

### Post-hoc stock timeout diagnosis

On 25 December, after stock publication, tested the two original `dma-wrap` first responses and the reference in separate fresh WASI guests. For a one-byte buffer containing `a`, start 0, count 1, limit 1: (1) a writer asserted it was called at most once and returned zero; require one call with the original byte and zero total, (2) a writer returned Boolean `True`; require `ValueError`. Both stock versions failed both assertions, while the reference passed both. The first probe bounds retries and demonstrates failure to stop without relying on a timeout. These probes did not enter the model prompts, feedback or registered scoring.

## Targeted replacement attempt 1 — complete

25 December 23:23:49 to 26 December 00:00:11 UTC, 2026. Source `3a34cb5`, seed 42, one Tesla T4, no restart. The step-64 checkpoint digest matched the [target fit](../../../reports/cognition/COG-EXP-032-target.json), and the initial prompt token fingerprint matched stock. Verified all 24 first responses and 17 repairs against digest, token and stop records. Independent WASI regrading and recount matched byte for byte. Exit 0 and no active sessions after release.

- [Receipt](../../../reports/cognition/COG-EXP-033-target.jsonl) SHA-256 `0be55eaec80a59346ec68ddd2478e9f22b079470a2584aef53df94c0e2f30dcc`.
- [Deployment](../../../reports/cognition/COG-EXP-033-target-deployment.json) SHA-256 `4fec90117a3b3b1c867daea63bb6899ad155b7de23dfe3d314764ff9c5162f1e`.
- Private transcript SHA-256 `bb69bbdb5c8af0f88bcd9dbfdcf074305423cebfb4e07d525d9327ec2558fd9c`.

## Random replacement attempt 1 — complete

26 December 2026, 00:08:06–00:42:58 UTC. Source `8625f84`, seed 42, one Tesla T4, no restart. The step-64 checkpoint matched the [random fit](../../../reports/cognition/COG-EXP-032-random.json), and the initial prompt token fingerprint matched stock. Verified all 24 first answers and 17 repairs against transcript digests, token counts and stop flags. Independent WASI regrading and recount matched byte for byte. Exit 0, confirmed no active assignments. For the exploratory comparison, align target and random by issue and wording, then compare `sha256` and the pair of public and full verdicts separately for each attempt.

- [Receipt](../../../reports/cognition/COG-EXP-033-random.jsonl) SHA-256 `7a32539ff451bc11fc1044900c76016fb78ecf28a800b682d35de4a2fe5d44ec`.
- [Deployment](../../../reports/cognition/COG-EXP-033-random-deployment.json) SHA-256 `31ab694ae3b610ed0c963b43228bc503ddcb9634b750b800a281e1463ba3228f`.
- Private transcript SHA-256 `346690ebe552aab6fffe0eb21443b69951e7128338d54f07af657089d5ac0ac4`.

## LoRA attempt 1 — complete

26 December 2026, 00:48:10–01:48:37 UTC. Source `480a8e1`, seed 42, one Tesla T4, no restart. Verified the step-64 checkpoint against the [LoRA fit](../../../reports/cognition/COG-EXP-032-lora.json) and initial prompt fingerprint against stock. Checked response digests, token counts and stop flags for 24 first answers and 19 repairs. Independent WASI regrading and recount matched byte for byte. Exit 0, no active assignments. No mask-only inference was attempted before deferral.

- [Receipt](../../../reports/cognition/COG-EXP-033-lora.jsonl) SHA-256 `b1bbea7aa9b8eab31f932eb92ec9ff65f4a9a209b76d68f8dc1af9e38685ff69`.
- [Deployment](../../../reports/cognition/COG-EXP-033-lora-deployment.json) SHA-256 `95bbab75e40c53fac4a5e3975426baf595ec66c54355fbf45bb80df2d72b5751`.
- Private transcript SHA-256 `3b422d8abe1841b57399af805a34fe8cb52faf07a1f05b175e0e3322ee893c42`.
