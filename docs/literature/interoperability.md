# Interoperability between neural components

For [MS6](../research/milestones/ms06.md), ask what the partners shared
before the swap and what was fitted afterwards. A shared teacher, paired
examples and a learned adapter give different meanings to a successful swap.
These are design comparisons, not reproductions or MS6 results.

## Translation modules

[EMNLP 2022](https://aclanthology.org/2022.emnlp-main.391/) · `duquenne2022tmodules` · encountered 2026-12-22 · Full text

**Source:** Duquenne et al. align separately trained encoders to fixed-size
LASER sentence embeddings. On Spanish → English FLORES devtest, the English
autoencoding decoder scored 30.4 BLEU; adding German → English training
raised that to 32.6 (Table 2, p. 5799). The authors flag sequences much
longer than sentences as a likely weakness (p. 5802).

**Our reading:** The unseen route still benefits from bilingual supervision.
For MS6, hold the encoder fixed and compare decoder training conditions on
names and quantities as the distance between question and evidence grows.
Translation quality alone cannot show that the core used the passage.

## Compatible features

[arXiv:2004.03898v3](https://arxiv.org/abs/2004.03898v3) · `gygli2020compatible` · encountered 2026-12-22 · Full text

**Source:** Gygli et al. adapted a feature extractor on unlabeled target
images using a frozen rotation-prediction head, then reused the source
classifier. Mean accuracy across CIFAR-10 ↔ STL-10 was 65.1% unchanged,
76.7% with test-time batch normalization statistics and 77.9% with rotation
adaptation (§5.1, Table 2, p. 7).

**Our reading:** Most of the gain over the unchanged model was available
without the auxiliary task. For MS6, report any target-language statistics
or tuning separately from Spanish transfer with all state frozen.

## Typed interfaces

[Neural Networks 139 (2021)](https://doi.org/10.1016/j.neunet.2021.03.034) · `castillobolado2021composable` · encountered 2026-12-22 · Full text

**Source:** Castillo-Bolado et al. report local VQA v1 accuracy of 54.87%
end to end, 54.49% with modular training and 56.66% after interface changes
(Table 2, p. 301). The last variant bounded attention masks, changed how
the question prior entered the model and expanded hyperparameter search.
The separate CLEVR depth test trained both variants end to end (§5.6,
Table 3 and Fig. 13, pp. 301–302).

**Our reading:** Neither comparison isolates an advantage of independent
training. For MS6, compare a bounded evidence mask with unconstrained scores
under matched training and search budgets. Remove support to check whether
the question prior still drives an answer.

## Relative representations

[arXiv:2209.15430v2](https://arxiv.org/abs/2209.15430v2) · `moschella2022relative` · encountered 2026-12-22 · Full text

**Source:** Moschella et al. represent inputs by similarities to corresponding
anchors in each language. With a Spanish encoder and English classifier on
binary Amazon reviews, mean weighted F1 over five seeds was 43.67 with
absolute features, 82.78 with translated review anchors and 78.53 with
WikiMatrix anchors (Table 4, p. 8).

**Our reading:** The classifier saw no Spanish training examples, but the
interface had paired sentences. For MS6, compare matched and shuffled anchor
pairs on unseen entities. Preserving sentiment need not preserve which
person performed an action.

## Model stitching

[arXiv:2106.07682v1](https://arxiv.org/abs/2106.07682v1) · `bansal2021stitching` · encountered 2026-12-22 · Full text

**Source:** Bansal et al. freeze two networks and train a map between layers
(e.g. a 1 × 1 convolution). For different initializations, their summary
reports up to three percentage points of extra classification error despite
centered kernel alignment sometimes reaching zero (Table 1, p. 5; CIFAR-10
experiment in Fig. 2A and §4).

**Our reading:** A fitted map tests whether the receiving network can use
recovered information. For MS6, compare a direct swap with a separately
reported adapter diagnostic. If only the adapter restores evidence selection,
the information may survive without being usable by the frozen core as is.
