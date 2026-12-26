# Stock 14B on independent maintenance problems

Owner: [COG-EXP-046](../../docs/research/record/COG-EXP-046.md) · [Evidence](../../docs/research/evidence/COG-EXP-046-evidence.md)

**Only 1/24 issues passed under both wordings.** Stock NF4 Qwen2.5-Coder-14B-Instruct passed the public examples included in 36 of 48 prompts but only five of those answers passed the full suite. These are paired first attempts, not 48 independent problems. No revision or selection was used.

| Domain | Public plain / negative | Full plain / negative | Both |
| --- | ---: | ---: | ---: |
| Lifecycle | 10 / 10 | 1 / 1 | 1/12 |
| API | 8 / 8 | 1 / 2 | 0/12 |
| Total | 18 / 18 | 2 / 3 | 1/24 |

The consistent success was `ha-spool`. The plain answer validated a byte count before consuming chunks and committed progress after each send. When a later send failed, the caller retained just the unacknowledged bytes. The API passes were cursor and overlay under negative wording and expiry under plain wording.

The first hidden regression was plain `ha-listeners`. It removed one-shot listeners before invocation, but skipped persistent listeners entirely and converted callback exceptions into list entries instead of propagating them. Passing the visible example therefore hid two separate contract violations. The 31 hidden failures make the public score a poor estimate of working fixes here. Different issue difficulty prevents a direct ranking against earlier panels or published benchmarks.
