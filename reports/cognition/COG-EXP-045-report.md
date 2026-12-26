# Does a public test improve a second attempt?

Owner: [COG-EXP-045](../../docs/research/record/COG-EXP-045.md) · [Protocol](../../docs/experiments/COG-EXP-045-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-045-evidence.md)

## Stock blind review: 16 of 17 answers repeated verbatim

Asked to review its previous work without seeing a diagnostic, stock NF4 Qwen2.5-Coder-14B-Instruct fixed **0/17** public failures. Only the plain `profile-gaps` answer changed, and it still failed an assertion. The seven original public passes were retained, including two that failed hidden checks. Full passes therefore stayed at **5/24 prompts and 1/12 issues under both wordings** (`sheet-range`). This tests one greedy review instruction, not independent sampling or a debugger with execution access.

## Stock informed review: one visible fix, no full recovery

Seeing the public test and failure category changed five answers rather than one. Public passes rose from seven to eight, but **0/17 revisions passed the full suite**. Full results stayed at 5/24 prompts and 1/12 paired issues: zero wins, zero losses and twelve ties against both blind review and the original baseline.

On plain `switch-settle`, the model changed the trigger from “at least the threshold” to “exactly the threshold.” That stopped repeat notifications during a long run and passed the visible example. It still tracked only the previous raw sample, not the last confirmed state. After a single noisy zero interrupted a confirmed run of ones, the next two ones caused another notification even though the switch had never changed. The patch fixed the visible symptom, not the underlying state tracking.
