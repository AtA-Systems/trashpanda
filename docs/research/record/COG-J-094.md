# Journal 094 · Match the pretrained objective to independent encoding

[COG-J-094 · Journal](../journal.md) · 2026-12-24 · COG-RQ-025

After [S2G](COG-J-093.md), check the training objective before adding supervision. [Multilingual E5](https://arxiv.org/abs/2402.05672) trains for independent embeddings; [ColBERT](https://arxiv.org/abs/2004.12832) scores contextual token matches after separate encoding. Neither promises exact answer extraction. [DensePhrases](https://arxiv.org/abs/2012.12624) instead learns phrase retrieval, relevant for a distinct span test. The [published multi checkpoint](https://huggingface.co/princeton-nlp/densephrases-multi) exceeds available local disk; no phrase weights or index downloaded.

**Decision:** [S2H](COG-EXP-020S2H.md) screens two bilingual retrieval checkpoints. Following Antigravity critique, include equal-word assignment reversals and reversed sentence order: simple overlap can win an individual-fact ranking. Retain frozen QA features and lexical controls. Do not treat retrieval success as a modular QA result.
