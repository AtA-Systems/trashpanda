# MS6 · Message format at fixed capacity

Owner: [COG-EXP-020S2A](../research/record/COG-EXP-020S2A.md)

**Proposed.** Use [S2 checkpoints and split rules](COG-EXP-020S2-protocol.md). Freeze each backbone. Encode the question and each passage independently so that a passage reader cannot secretly do question answering. Emit one message per input, with no source text or hidden states available to the receiver.

## Four candidates

| Arm | What the reader transmits | What can fail |
| --- | --- | --- |
| A · Typed | Predicted predicate, role, polarity, local mention and reference records under a fixed training-derived schema | Unlisted relations or overflow may erase necessary distinctions. |
| B · Continuous | Learned queries cross-attend to contextual tokens and emit ordered FP16 vectors with no assigned semantic roles | A receiver may learn only one reader’s coordinates. |
| C · Quantized | The same pooling followed by nearest-code lookup; send integer indices into a shared training-only frozen codebook | Codes can collapse or acquire different meanings despite identical numbering. |
| D · Anchored | The same pooling followed by similarities to an ordered bank of fixed semantic references, sent as FP16 scores | Reference coverage may be narrow; nearby messages may still reverse who did what. |

For D, pair independently authored training descriptions of the same situation by reference ID. Include hard negatives differing by role, polarity or referent. Encode each language’s references with its frozen S2 backbone, pool and normalize once, then freeze. For each learned query transmit its cosine similarities to that language’s reference vectors in shared ID order. No private residual vector. This is a test of [relative representation](../literature/interoperability.md#relative-representations), not proof the coordinates align. Shared reference meanings are explicit supervision, not independent discovery.

## Isolate format first

Fix message length within arm, disallow copy pointers and test two hard limits (proposed 256 and 1,024 serialized bytes **per input**). Charge masks, indices, headers, precision, provenance and padding. Fit widths, reference counts and code counts inside the limits; report actual useful bytes, embedding capacity, installed tables and receiver work. Never equate a float with an index. Count overflow as failure. Reject implementation-specific metadata channels.

Give all arms the same training descriptions, reference IDs, labels, initialization policy, alignment work and fixed-capacity probe architecture after a charged format-specific input projection. Fit each reader independently on local semantic contrasts and reference identification, not final QA. Record extra schema supervision for A and codebook fitting for C; unmatched comparisons are descriptive. Fit a fresh readout on English messages only, freeze it and test both languages. Also fit within-language readouts to distinguish weak extraction from incompatible coordinates. No probe is the downstream core.

## Decision

Primary: percentage of independent families with correct role, polarity and referent decisions on both the original and its meaning-changing contrast, stable under paraphrase. Report each phenomenon, held-out predicates, unfamiliar entities and length bins separately. Compare complete serialized inputs for incompatible targets; count collisions, but do not mistake floating-point uniqueness for recoverability. Report code occupancy and collapse for C. No distance-only pass.

Require both within-language readouts to beat a shuffled-message control on each phenomenon. Report English-readout transfer separately. Rank eligible arms by worst-language transferred family accuracy at each cap, breaking ties by lower total work. Advance the strongest non-D alternative and D if eligible to [S2B](COG-EXP-020S2B-protocol.md). If D fails, test length and pointers on the alternative alone. If none qualifies, stop. Keep bandwidth fixed here so D cannot win simply by transmitting more.
