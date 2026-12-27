# Fixed-mask receipts

Owner: [COG-EXP-061](../record/COG-EXP-061.md)

[Protocol and replay commands](../../experiments/COG-EXP-061-protocol.md) · [Report](../../../reports/cognition/COG-EXP-061-report.md)

## Qualification

[Qualification receipt](../../../reports/cognition/COG-EXP-061-qualify.json) SHA-256 `8aaeaafce2a29e16d54e911ad8c36388b604f0884d7ddf981fc08f45404f619b`. Source `d49c521`, first and only attempt. All 58 transferred files matched the source and input pins. The worker audited pristine parameters, positive-zero writes and recovery of the stock digest before and after generation. The controller reconstructed the frozen index set, compared all ordered answer lists directly against the private 058 trace, checked decoding against the pinned tokenizer and reproduced the double-WASI receipt byte for byte. Release and zero assignments verified. No test inputs went to the qualification worker.

## Held-out stock

[Stock receipt](../../../reports/cognition/COG-EXP-061-stock.json) SHA-256 `8ee974fd547818f3dcd18c8858a58ac9d56607436a7899babe2a361fef9a77de`. Source `8aebb38`, one attempt. The controller verified the 256 ordered task records, pinned tokenizer decoding and byte-identical repeated WASI grading. The runtime was released before grading; independent checks confirmed zero sessions and assignments.
