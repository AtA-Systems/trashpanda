# Scaling and efficiency

[Register](README.md) · [18Z design](../experiments/cognition-18z.md)

## Model scale

[Qiu et al.](https://aclanthology.org/2022.emnlp-main.624/) · `qiu2022scale`

**Source:** EMNLP 2022 proceedings, §3.1, Fig. 2 and Tables 6–7: on
1,050 COGS generalization examples with variable-free outputs, fine-tuned
T5 exact match rose from 88.7% (Small) to 90.5% (Base)
then ended at 89.8% (11B). PaLM with non-oracle in-context examples
rose from 32.1% (8B) to 58.8% (540B). The steeper curve still ended
lower; the comparison changes model family as well as adaptation method.

**Our reading:** Distinguish extra parameters from extra examples and
optimization. The 18Z comparison uses much smaller readers trained from
scratch, so these curves do not predict a winner. Equal update counts,
equal counted computation and validation-selected weights answer different
questions. The [T4 benchmark](../../reports/cognition/18z-t4-benchmark.md)
measures execution speed, not accuracy or sample efficiency.

**[MS6](../research/milestones/ms06.md) · 2026-12-22:** Vary encoder size while holding the
interface, training examples and core training procedure fixed. Compare
evidence selection and abstention at matched compute as well as final
accuracy. A gain only in copying names would not show better evidence use.
