# What might Trashpanda contribute?

[Register](README.md) · Retrospective assessment, 2026-12-22 · [Research limits](../research/findings.md)

**The best candidate is a test of interchangeability, not a new kind of module.** Can a replacement change exactly the behavior it should, while the other components stay frozen? The papers in this register give no basis for claiming priority. A useful contribution could be a reproducible way to answer that question, including cases where the interface makes success impossible.

The closest precedent for the architecture is [Castillo-Bolado et al.](interoperability.md#typed-interfaces): they already trained reusable modules against explicit interface requirements. For bilingual transfer, [T-Modules](interoperability.md#translation-modules) and [relative representations](interoperability.md#relative-representations) show why “independent” does not mean “without coordination.” A shared teacher or paired anchors can supply the agreement.

## What is already established?

| Prior work | What remains worth testing here |
| --- | --- |
| [Gygli et al.](interoperability.md#compatible-features) train for direct reuse. [MAD-X](multilingual-representations.md#mad-x) separates language and task adapters. | State the common supervision and anchors. With no new fit for a particular pairing, can a replacement reader preserve the answer and a replacement writer change only its language? |
| [Stitching and relative representations](interoperability.md) show different ways to connect representations. A fitted bridge and a fixed set of corresponding examples supply different alignment information. | Report drop-in results separately from what can be recovered with a learned connector. Count the cost of alignment, including failed starts. |
| [ReasonFormer, UniR, LINC and neural modules](modular-reasoning.md) separate parts of reasoning from representation or execution. | With the same readers, writers and inputs, can changing only the core produce the required disagreements **and** preserve cases where the operations agree? |
| [LatentCommBench](latent-communication.md#latentcommbench) intervenes on messages and compares quality with communication cost. | Show that a second receiver uses the same evidence correctly. Message similarity or successful reconstruction alone cannot establish that. |

## What Trashpanda has actually shown

[MS4](../research/milestones/ms04.md) tested two answer languages from one core pass on restricted synthetic reading. [MS5’s reversible swap](../research/record/COG-J-053.md) tested a different property: direct reading, then two-hop reasoning, then direct reading again. An indirect chain should change the answer from unsupported to supported; disconnecting it should remove that support. This is more informative than asking whether both installations score well on separate tasks.

The distinction matters in both directions. A shortcut could solve those chains, and [the conversation screen](../research/record/COG-EXP-019F0.md) found different requests arriving as identical inputs. No deterministic core seeing only those inputs can answer both correctly. That failure locates a limit of the particular input path, not of modular reasoning. The [MS5 closure](../research/record/COG-J-068.md) does not establish general interchangeability, ordinary reading or lower cost.

## MS6 priorities

1. **Test the reader before fitting the core.** On held-out documents and entities, keep the question fixed: “Who received the grant?” Change the recipient, paraphrase without changing it, then remove the award sentence but leave both names in a distractor. Require change, stability and abstention respectively. Check for identical complete core inputs across conflicting cases. [HANS](compositional-generalization.md#hans) motivates the controls.
2. **Locate the loss.** Compare predicted and supplied-correct facts with the same core, then feed the correct answer record to each writer. Score evidence, answer meaning and abstention separately for EN→EN, EN→ES, ES→EN and ES→ES. Separate copying an unseen name from expressing a date or quantity differently. [LINC](modular-reasoning.md#linc) illustrates why lost premises can look like justified uncertainty.
3. **Test reuse against a simpler alternative.** Freeze language partners, train the core on English only and test Spanish without adaptation. Compare with direct QA and a text handoff given the same evidence. Report paired repairs and regressions, bytes, latency and total training work using the [architecture accounting](../research/architecture.md#what-performance-means-here). A gain that needs pair-specific tuning is adaptation, not a drop-in success.

These are suggestions for [MS6](../research/milestones/ms06.md), not a protocol or authorization. Supply the passages; leave search to [MS7](../research/milestones/ms07.md).
