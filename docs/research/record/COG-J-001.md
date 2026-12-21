# 001 — Can language change while reasoning stays put?

[COG-J-001 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

Recorded: 2026-12-14 UTC · Retrospective reconstruction

Imagine teaching a system to follow a route, then adding Spanish. Should we have to teach it to follow routes again?

The [original proposal, #69](https://github.com/AtA-Systems/trashpanda/issues/69), put a shared recurrent core between two language modules. An encoder turns a question into an array of numbers. The core works on that representation, potentially over several steps. A decoder turns its answer into text. Words and token IDs stay inside the language modules. The proposal also allowed the core to consult external memory.

**Independent training still needs an agreement about meaning.** Each module can train against a fixed reference for what its inputs and outputs mean, without training with its eventual partners. That is a narrower claim than expecting unrelated models to understand each other spontaneously.

A practical test is to replace one module, leave its partners' weights untouched and see which answers survive. A stronger test is to add a language without showing the new modules how to solve the tasks in that language. If they still work, that would support the idea that the core carries a reusable capability.

Joint training might preserve information that a fixed interface discards. Before comparing those approaches, we needed a working system in which we could change one part at a time.

[Journal](../journal.md) · [Next: the bilingual prototype](COG-J-002.md)
