# Does a public test improve a second attempt?

Owner: [COG-EXP-045](../../docs/research/record/COG-EXP-045.md) · [Protocol](../../docs/experiments/COG-EXP-045-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-045-evidence.md)

## Stock blind review: 16 of 17 answers repeated verbatim

Asked to review its previous work without seeing a diagnostic, stock NF4 Qwen2.5-Coder-14B-Instruct fixed **0/17** public failures. Only the plain `profile-gaps` answer changed, and it still failed an assertion. The seven original public passes were retained, including two that failed hidden checks. Full passes therefore stayed at **5/24 prompts and 1/12 issues under both wordings** (`sheet-range`). This tests one greedy review instruction, not independent sampling or a debugger with execution access.
