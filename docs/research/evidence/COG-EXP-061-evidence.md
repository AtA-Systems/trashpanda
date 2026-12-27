# Fixed-mask receipts

Owner: [COG-EXP-061](../record/COG-EXP-061.md)

[Protocol and replay commands](../../experiments/COG-EXP-061-protocol.md) · [Report](../../../reports/cognition/COG-EXP-061-report.md)

## Qualification

[Qualification receipt](../../../reports/cognition/COG-EXP-061-qualify.json) SHA-256 `8aaeaafce2a29e16d54e911ad8c36388b604f0884d7ddf981fc08f45404f619b`. Source `d49c521`, first and only attempt. All 58 transferred files matched the source and input pins. The worker audited pristine parameters, positive-zero writes and recovery of the stock digest before and after generation. The controller reconstructed the frozen index set, compared all ordered answer lists directly against the private 058 trace, checked decoding against the pinned tokenizer and reproduced the double-WASI receipt byte for byte. Release and zero assignments verified. No test inputs went to the qualification worker.

## Held-out stock

[Stock receipt](../../../reports/cognition/COG-EXP-061-stock.json) SHA-256 `8ee974fd547818f3dcd18c8858a58ac9d56607436a7899babe2a361fef9a77de`. Source `8aebb38`, one attempt. The controller verified the 256 ordered task records, pinned tokenizer decoding and byte-identical repeated WASI grading. The runtime was released before grading; independent checks confirmed zero sessions and assignments.

## Held-out masked arm and pairing

[Masked receipt](../../../reports/cognition/COG-EXP-061-masked.json) SHA-256 `c5c93de0c6a486ba168020e5c66ca33b3f30364ed692a4fa0e9af57377966318`. Source `778b74e`, one attempt. All 54 shared archive files matched byte for byte; the only additional files were the four pinned mask parts. The worker checked the parameter digest and physical zeros before and after inference. Release and zero assignments were independently verified, as were the mask indices, tokenizer decoding and byte-identical grading replay.

Compare the two public test receipts' ordered `tasks` arrays directly: they match in full, including every task ID, token digest, text and source digest, ending and verdict. The 256 corresponding private JSONL records also matched byte for byte after excluding the header and timing footer. No raw completions or model weights are published.
