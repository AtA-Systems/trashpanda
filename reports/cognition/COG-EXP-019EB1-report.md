# Bilingual handoff · The same question, two stores and a restored reader

Owner: [COG-EXP-019EB1](../../docs/research/record/COG-EXP-019EB1.md)

22 December 2026 · [Protocol](../../docs/experiments/COG-EXP-019EB1-protocol.md) · [Evidence and replay](../../docs/research/evidence/COG-EXP-019EB1-evidence.md) · [Decision](../../docs/research/record/COG-J-064.md)

**All three frozen tool cores passed the strict wiring diagnostic.** They used real object IDs directly behind the frozen English and Spanish language components. The original reader returned exactly to its earlier behavior. The test used familiar, retired vocabulary. It is not a qualification on new language groups.

## What changed with the core?

In `same_object/0/1-000/S1/1` the passage rules out the kitchen and dining room for the yellow notebook. It also includes a black notebook and contradictory evidence about a black blanket. The reader answered “not specified” / “no se especifica”. The tool core requested the yellow notebook. With one store it answered “the basement” / “el sótano”; with the other, “the garage” / “el garaje”. Reinstalling the reader restored the original response. See zero-based reader index 1 and live indices 3–4 in the traces.

For each start and input language, **80/80 nonempty inputs requiring a call** had two correct, different bilingual answers under two permitted store hits. Within each pair the input tokens, event wire and requested key were identical. The reader received that same input wire and never dispatched a lookup. This contrast tests reliance on the reply, not just agreement on the final room.

## Results by start

Each tool cell requires all of: correct premise and query, dispatch decision, arguments, response transport, charges, valid terminal meaning and both output languages. The live columns respectively require EN→EN plus EN→ES, and ES→EN plus ES→ES. Supplied arms bypass the encoder, not the tool or decoder.

| Start | Tool step | A: anonymous supplied | B: real supplied | C: English input | C: Spanish input | Reader local accuracy per language | Restored traces per language |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18001 | 85,000 | 594/594 | 594/594 | 594/594 | 594/594 | 123/144 | 144/144 |
| 18002 | 155,000 | 594/594 | 594/594 | 594/594 | 594/594 | 138/144 | 144/144 |
| 18003 | 50,000 | 594/594 | 594/594 | 594/594 | 594/594 | 111/144 | 144/144 |

A and B agreed after translating the anonymous argument and reply IDs for comparison only. Both live languages reproduced every ordered real-ID grid and the supplied real-ID decisions and outputs. There were no hidden extraction failures, invalid actions, extra calls or decoder errors. All weight fingerprints matched. The reader made 21, 6 and 33 local-answer errors respectively per language despite correct fields and valid terminals. These errors were reproduced, not corrected. Reader accuracy uses a local-only target on 144 nonempty inputs and is not directly comparable to tool accuracy across source versions.

Each tool column per start covered 232 same-object, 232 same-color, 120 absent and 10 bare requests. All 146 initial cases passed every version: 144 nonempty cases and two bare layouts sharing the same question. Of 594 requests, 128 finished locally (64 empty and 64 misleading stores); 466 called once (164 permitted hits, 56 excluded hits, 82 misses, 82 wrong-object and 82 wrong-color replies). That is 1,060 logical cognitive calls per column. No language-dependent correction or lookup argument repair was applied.

## Scope and cost

The panel used 72 six-fact passages. The only queried keys were black, yellow and purple notebooks and the black blanket. Gray occurred only in replies; blue, green, red and white were not exercised. The three nonempty item triples did not match those in the checked E.1, E.2 language or E.2 context fixtures. This does not make the vocabulary unseen. Repeated versions, shared bare questions, layouts and language routes are not independent replications. Counts describe this fixed small panel; they do not estimate reliability on new keys or ordinary prose.

The comparison used the bounded two-turn E.1 endpoint, not unchanged one-pass `System.read`. CPU FP32 inference used 64 lanes for scalar specialist calls, not the W3 T4 scorer's 1,024. Agreement here is not a cross-device numerical equivalence test. The failed E.2 language gate, earlier singleton and context errors, and W3 start 18003's late regression remain on record.

One local run, 1:11:49–1:15:30 PM Chicago time (CST), **221.523 s of 1,800 s** including setup and saving. Intel Core i9-10900KF, x86-64, two PyTorch CPU threads, Python 3.12.3, PyTorch 2.15.0+cpu, tokenizers 0.23.3. No GPU, sampling, fitting, retries or recovery. The last block's recorded elapsed time (221.260 s) precedes archive writing. No peak RAM measurement was taken.
