# Engineering roadmap archive

> **Archived.** For current work, see the [research roadmap](../research/roadmap.md).

The proposals below explain historical software work, not current commitments.
See the [current publishing conventions](../research/publishing.md); the
[former publication plan](research-publication-plan.md) is retained below for
history.

| Historical workstream | Starting point | Historical proposed next step |
| --- | --- | --- |
| [Complete First Model](first-model.md) | Local Llama pipeline and bounded experiment records | Harden recovery/validation and deliver the actual full-budget run with independent durable artifacts |
| [Model-bound provenance](provenance.md) | Versioned records, portable bundles, offline verify, adopter policy/signing, Sourcelume exchange | Extend optional adapters and retain explicit evidence/governance boundaries |
| [Selectable models](model-selection.md) | Tiny Llama and GPT-2 selected with `--model`; [catalogue](../models.md) | Add more explicit model adapters without abandoning provenance and recovery contracts |
| [Federated training](federated-training.md) | Local synthetic CPU multi-process prototype | Extend to cross-organization transport, authentication and validated privacy protections |
| [Modular cognition](../research/roadmap.md) | Bilingual research prototype and controlled component studies | Test interface fidelity before an integrated language POC. [Research journal](../research/journal.md) |

## Sequencing and decisions

Recovery and truthful artifact identity are foundations for model-bound provenance.
Additional model adapters should preserve that contract. Federation needs both,
plus separate security/privacy and governance design; keeping data local is not
by itself a confidentiality guarantee.

The remaining proposed designs deliberately list open decisions and acceptance
evidence. Provenance's local record schema and CLI, plus the bounded local
federation fixture, are implemented; registry publication, adopter governance,
cross-organization transport and privacy guarantees remain proposed rather than
silently advertised as project authority.

First Model's exclusions keep that milestone small. They do not define permanent
exclusions for Trashpanda's broader mission.
