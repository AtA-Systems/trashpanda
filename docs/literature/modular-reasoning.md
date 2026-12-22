# Modular reasoning

[Register](README.md) · [MS6: real-world language acquisition](../research/milestones/ms06.md)

All five reviews cover the full text. The MS6 comparisons are design questions, not reproductions or evidence of prior influence.

## ReasonFormer

[Zhong et al.](https://aclanthology.org/2023.findings-acl.480/) · `zhong2023reasonformer` · encountered 2026-12-22

**Source:** ReasonFormer routes representations through cascaded reasoning modules. In few-shot adaptation across six tasks, mean accuracy was 32.4% both with all parameters trainable and with reasoning modules frozen. Freezing both reasoning and representation modules yielded 30.2%, still tuning 188M parameters (Findings of ACL 2023, p. 7593, Table 3).

**Our reading:** Freezing parts of a pretrained system does not test independent training. For MS6, compare the original pairing with an independently trained language partner, holding the core fixed. Report each route: an unchanged mean can hide losses.

## Universal Reasoner

[Kim et al.](https://proceedings.mlr.press/v306/kim26f.html) · `kim2026unir` · encountered 2026-12-22

**Source:** UniR trains a smaller model to guide a frozen backbone by adding next-token logits. On five math benchmarks the 1.5B module raised mean pass@1 from 33.7 to 42.7 (PMLR 306, Table 1). With different tokenizers and EVA alignment, trained Llama guidance beat untrained guidance (18.3 vs 12.7) but fell short of Qwen alone (35.6; Appendix D.2, Table 10).

**Our reading:** A gain over an untrained module need not justify adding the module. MS6 should also compare against a direct question-answering baseline, especially on unfamiliar names crossing language boundaries. Logit addition does not demonstrate a shared meaning representation.

## LINC

[Olausson et al.](https://aclanthology.org/2023.emnlp-main.313/) · `olausson2023linc` · encountered 2026-12-22

**Source:** LINC translates premises and conclusions into first-order logic for Prover9. GPT-4 with LINC reached 98.3% mean accuracy on a balanced synthetic ProofWriter subset with bootstrapped ten-way voting. On FOLIO it trailed chain-of-thought without a significant difference (McNemar p = 0.58; EMNLP 2023, p. 5157, Figure 3 and discussion).

**Our reading:** A prover can return uncertainty because the translation dropped a premise. For MS6, compare extracted facts with manually supplied facts before counting abstention as correct. Remove the supporting sentence separately to test genuinely missing evidence.

## Neural Logic Machines

[Dong et al.](https://arxiv.org/abs/1904.11694v1) · `dong2019nlm` · encountered 2026-12-22

**Source:** Neural Logic Machines apply shared learned rules to predicates over object tuples. Trained on 20-person family trees, they achieved 100% accuracy on all five family tasks at both 20 and 100 people, given kinship predicates (arXiv v1, p. 7, Table 1).

**Our reading:** More entities do not test whether a reader can bind a pronoun to the right one. In MS6, reverse two participants in otherwise matched prose and check whether the extracted relation and answer both reverse in English and Spanish.

## Neural Module Networks

[Andreas et al.](https://arxiv.org/abs/1511.02799v4) · `andreas2015nmn` · encountered 2026-12-22

The [CVPR 2016 paper](https://openaccess.thecvf.com/content_cvpr_2016/html/Andreas_Neural_Module_Networks_CVPR_2016_paper.html) uses the shorter title above. The bibliography follows the reviewed preprint.

**Source:** A question parse determines how jointly trained visual modules connect. Without six-module training questions, the network scored 89.7% on six-module SHAPES questions. On VQA test-dev, adding a whole-question LSTM raised overall accuracy from 42.7% to 54.8% (arXiv v4, p. 7, Tables 2–3).

**Our reading:** Generalizing to larger layouts is not independent module exchange. A question-only path may help without reading evidence. For MS6, keep the question fixed and replace the supported answer in the passage; check whether the response follows the edit.
