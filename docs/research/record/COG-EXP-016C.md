# How small can a decoder be for short bilingual answers?

**COG-EXP-016C · MS3 · Reported**

[Evidence and reproduction](../evidence/16.md) · [Decision](COG-J-033.md) · [Findings](../findings.md)

We trained 24 decoders on clean answer slots, then gave them identical frozen upstream predictions. Training covered 40 symbol–style combinations per language. Eight more combined familiar symbols with a different trained frame. The decoder never received the question.

**Width 64 sufficed for the clean inventory, not perfect integrated answers.** At 1,000 updates every width produced all 48 withheld clean outputs across parents and languages. On familiar default sentences from language inputs, 64 reached 5,783/6,144 pairs versus 5,800 for fresh 256. The difference varied by parent. On the withheld subset, 64 produced 5,884/6,120 correct individual alternatives versus 5,982 on the same questions in default style.

**Decision:** Carry 64 and the 256 reference into [composition](COG-EXP-016D.md). Direct reconstruction does not establish robust decoding of imperfect slots, unseen syntax or fluency. Reopen size when the answer interface or expressive demand changes.
