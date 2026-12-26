# The 30B coder solved alias routing but passed fewer maintenance tests

Owner: [COG-EXP-040](../../docs/research/record/COG-EXP-040.md) · [Protocol](../../docs/experiments/COG-EXP-040-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-040-evidence.md)

**On first answers, the 30B deployment solved one of twelve issues under both wordings, versus two for the 14B coder.** From the 30B side that is one win, two losses and nine ties. Neither received credit for repairs.

| Stock deployment | Public plain / negative | Full plain / negative | Both wordings |
| --- | --- | --- | --- |
| 14B NF4 | 8 / 6 | 4 / 2 | Locale cache, configuration errors |
| 30B IQ3_XXS | 5 / 2 | 2 / 1 | Alias routing |

The 30B coder followed multi-hop aliases, detected cycles and grouped duplicate deliveries in order under both wordings. The 14B answers passed the visible alias checks but failed hidden tests. In the opposite direction, the 30B plain locale-cache answer included file labels and nested fences in the extracted modules, causing a syntax failure. Its refresh logic also attempted to remove a single locale key despite storing composite keys. The plain parcel answer truncated fractional kilograms instead of rounding up.

The first 30B hidden failure was seat booking. It validated the batch before mutation but treated Boolean values as integers and assumed the iterable had a length and could be traversed repeatedly. Four of seven public passes failed hidden checks. Across 24 answers there were six syntax failures, two format failures and one cap. The plain retry-budget answer passed; the negative version failed syntax.

Startup took 175.86 s. The 24 requests took 190.46 s in total for 3,566 generated tokens including stops, with sampled GPU use peaking at 12,102 MiB. These small, previously inspected cases do not establish general superiority or a wording effect. Size, precision, runtime and prompt framing differ between deployments.
