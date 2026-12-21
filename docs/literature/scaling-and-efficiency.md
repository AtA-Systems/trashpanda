# Scaling and efficiency

[Register](README.md) · [18Z design](../experiments/cognition-18z.md)

## Model scale

[Qiu et al.](https://aclanthology.org/2022.emnlp-main.624/) · `qiu2022scale`

**Source:** Across pretrained semantic parsers, scaling curves differed by
adaptation method. Full fine-tuning often gave flat or negative compositional
generalization curves, while in-context learning showed positive scaling.

**Our reading:** Distinguish extra parameters from extra examples and
optimization. The 18Z comparison uses much smaller readers trained from
scratch, so these curves do not predict a winner. Equal update counts,
equal counted computation and validation-selected weights answer different
questions. The [T4 benchmark](../../reports/cognition/18z-t4-benchmark.md)
measures execution speed, not accuracy or sample efficiency.
