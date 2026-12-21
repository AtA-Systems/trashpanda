# Does changing the representation of facts fix bilingual reading errors?

**COG-EXP-018B · MS4 · Reported**

No reader qualified. With the same supervised fields, categorical and hybrid codes gave nearly identical poor results on [18A](COG-EXP-018A.md) development pairs. Requiring both answers exactly right, categorical reached 19.58% for English input and 13.33% for Spanish; hybrid reached 19.79% and 13.54%. These rates held for either output language. The unordered control got zero pairs. Direct text did better on Spanish input and worse on English input.

After seeing the failure, we replaced parts of the predicted input to the frozen core. On categorical, supplying the correct question raised mean pair accuracy from 16.46% to 20.31%; supplying passage facts instead raised it to 80.83%. Supplying both reached 99.58%. These are **content codes**, not generated answers. The supplied facts already resolve roles and senses. The result localizes a major loss to reading the passage without showing that extraction is the only problem.

Wording and combinations changed together. [18B2](COG-EXP-018B2.md) proposed separating them. No semantic certification, representation winner or confirmation readout follows from this diagnostic.

[Measurements](../../../reports/cognition/18ab.md) · [Evidence and replay](../evidence/18ab.md) · [Decision](COG-J-035.md) · [Findings](../findings.md)
