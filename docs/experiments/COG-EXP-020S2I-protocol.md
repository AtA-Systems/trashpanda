# MS6 · Can independently encoded phrases answer the later question?

Owner: [COG-EXP-020S2I](../research/record/COG-EXP-020S2I.md)

**Exploratory English screen, 24 December 2026.** Test [DensePhrases](https://arxiv.org/abs/2012.12624) directly on supplied English passages, not open retrieval. “Multi” denotes multiple training datasets, not established bilingual capability. No training, index, search, GPU or retraining a partner. One offline CPU run, two threads, 30 minutes including any interruption. Stop on invalid inputs, nonfinite scores or resource limits. No retuning. [Pinned inputs](../../reports/cognition/COG-EXP-020S2I-inputs.json).

## Frozen inference

Use the released phrase encoder and both query encoders, loaded strictly as BERT from the verified restricted weights-only state dictionary. SpanBERT cased WordPiece, untitled passages, final question mark removed per upstream processing. Encode each unique document once without questions or marked spans. Use the two query CLS vectors as start and end keys; sum their raw dot products with the corresponding passage token states. Exhaustively maximize over legal spans of 1–10 content tokens, excluding special tokens and padding. Break ties by earliest start then earliest end. No approximate index, filter pruning, normalized text matching or null calibration. Use source character offsets only to render the selected span. Neither choice strings nor gold locations enter scoring. This tests a matched three-encoder system, not independent interchangeability, a text-free writer or a new core.

## Panels and decision

1. Reuse supported English quantity and date families from [S2E](COG-EXP-020S2E-protocol.md). Two questions about different names with different answers on original, assignment swap and paraphrase. Six strict exact answers per complete family. Score 16 families and 96 decisions per property per wording. Count predictions equal to the other value and repeated responses within each pair. The first-value shortcut cannot solve a pair. Compare descriptively with S2E native joint QA on identical assessment questions; no joint rerun.
2. Reuse [S2H](COG-EXP-020S2H-protocol.md) English two-document contrasts. Both contain the same answer string but only one supports the requested relation. Select evidence by higher best legal span score; ties fail. Compare 128 decisions and 16 all-eight families. Also count exact answers on the supporting document alone, and all-eight families requiring both correct evidence and answer. Store supporting-document prediction first for auditing only; documents are scored independently.

Use S2G changed wording as primary; report earlier familiar wording separately. Both are retrospective templates; neither is necessarily unseen in pretraining. Consider the system a promising **single supplied passage** baseline only at ≥12/16 complete families in each value task on changed wording. For the **two-passage** use case additionally require ≥96/128 strict evidence wins and ≥8/16 joint complete families. Descriptive engineering thresholds, not qualification. Do not infer abstention from forced extraction or collapse the two decisions. No automatic follow-up.
