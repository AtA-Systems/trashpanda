# Journal 098 · Test support before ranking or scaling

[COG-J-098 · Journal](../journal.md) · 2026-12-24 · COG-RQ-025

**Decision:** [S2I](COG-J-097.md) extracted plausible values from unsupported passages. [S2J](COG-EXP-020S2J.md) trains a separate verifier on one proposed span and one passage at a time. Following Antigravity critique, contrast span-only and passage-aware decisions and test unseen argument order rather than rewarding name proximity. This is a targeted design review, not a systematic survey.

## What the literature changes

- [FEVER](https://arxiv.org/abs/1803.05355) separates refutation from insufficient information. Here the wrong person’s fact is unsupported; the verifier does not infer its negation. [Can NLI Models Verify QA Systems’ Predictions?](https://aclanthology.org/2021.findings-emnlp.324/) motivates testing rejection and retained correct answers together. Their text reformulation and NLI training are not the frozen interface tested here.
- [HANS](https://arxiv.org/abs/1902.01007) shows why high lexical overlap needs adversarial tests. Use identical words across assignment changes and roles where proximity misleads. [Decomposable attention](https://arxiv.org/abs/1606.01933) motivates comparing aligned features; our much narrower readout sees no question tokens or gold alignment.
- [Sentence-BERT](https://arxiv.org/abs/1908.10084) and [DensePhrases](https://arxiv.org/abs/2012.12624) train representations for different comparisons. Neither establishes that a separate binary verifier can recover support from frozen endpoint features. Do not silently substitute a joint text encoder.

## Multilingual counterpart check

A targeted search of the [DensePhrases releases](https://huggingface.co/models?search=densephrases) and cross-lingual phrase literature found an [Icelandic–English DensePhrases adaptation](https://aclanthology.org/2022.mia-1.4/) with [released weights](https://huggingface.co/vesteinn/open-qa-icelandic-english-densephrases). It is a precedent, not Spanish support. [XPR](https://aclanthology.org/2022.acl-long.288/) and [CCPR](https://aclanthology.org/2024.findings-emnlp.383/) address cross-language phrase correspondence, not locating an answer to an independently encoded question in Spanish prose. [XOR QA](https://arxiv.org/abs/2010.11856) addresses cross-language evidence access. No verified drop-in English–Spanish phrase QA checkpoint was identified in these sources. That is not a claim of nonexistence. Keep Spanish qualification open; do not evaluate an English checkpoint as if it were bilingual.
