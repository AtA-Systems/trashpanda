# Journal 042 · Do not train a new core behind a reader that loses the premises

[COG-J-042 · Journal](../journal.md) · 2026-12-21 · COG-RQ-019

**Question.** Could the original 18B language components and direct reader isolate a new transitive operation? [Scope](COG-J-041.md) · [Preflight](../ms5-preflight.md)

**Evidence.** [MS5A](../../../reports/cognition/ms5a.md) found perfect single-comparison extraction but no complete multi-comparison inputs. Supplying correct graphs did not restore abstention. The decoders expressed every tested answer.

**Decision.** Stop this literal comparison before fitting a reasoning core. Replacing only the reference core cannot fix the missing premises. Neither a larger model nor a broader interface follows from these results: the existing schema carried the supplied graphs.

**Reopen** with evidence that both premises survive and a direct reader distinguishes support from absence. A useful next proposal is to vary multi-fact exposure for extraction and missing-evidence supervision for the reader separately, without teaching transitive conclusions. New weights would test reuse of a new generation. Use fresh evaluation worlds. No training, new allocation or extension of MS5 scope is authorized.
