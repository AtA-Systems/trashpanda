# Both review conditions already contained public tests

Owner: [COG-EXP-045](../record/COG-EXP-045.md)
Corrects: [COG-EXP-045](../record/COG-EXP-045.md)

26 December 2026. The [report](../../../reports/cognition/COG-EXP-045-report.md) and inherited design language may suggest that blind review lacked access to the public test. That interpretation is incorrect. `scripts.ms8_repair.request` appends the public check. `scripts.ms8_feedback.prompts` keeps the original request as the first turn for both policies. The informed final turn explicitly identifies failure, states its category and **repeats** that check. The blind final turn requests review without those additions. Both include the same previous answer.

Reconstructed the four conversations sets using `prepare` and `prompts` on the pinned private streams. For each eligible case and style, checked membership of `case.public.strip()` in the first and last message contents. First turn: 17/17 stock and 13/13 copied in each policy. Final turn: zero in blind and all in informed. No scores change. The contrast concerns a repeated test plus explicit failure information, not first access to a test or the category in isolation. There were no additional full repairs from this combined prompt change. The quota repair without a new diagnostic was not test-free. Original protocols, evidence and receipts are preserved.
