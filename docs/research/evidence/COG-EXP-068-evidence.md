# C startup failure and release audit

Owner: [COG-EXP-068](../record/COG-EXP-068.md)

[Protocol](../../experiments/COG-EXP-068-protocol.md) · [Report](../../../reports/cognition/COG-EXP-068-report.md)

Source `1a2ba53339482a098b4f57449009cffa7a789116`. All 55 source/input pins matched. The noninteractive storage probe and idle checks passed. The worker reached [the runner](../../../scripts/ms8_train66.py) line 135 after restoring stock values at line 129. [ScalarEdit](../../../scripts/ms8_scalar62.py) line 81 raised `ValueError: selected weights must already be zero` before AdamW creation. The controller's `RuntimeError: missing frame: part0` was a consequence, not a storage failure. Private worker stderr SHA-256: `a86d4943b00fec2a436db710f5d9cd361781a71e86db54ccc50444f41b8ebb10`.

No updates, no restored boundaries, no checkpoint parts and no result mapping. The first expected boundary directory was empty. The terminal verifier rejected the missing boundaries. The existing [test_reject_unzeroed](../../../tests/test_ms8_scalar62.py) exercises this constructor guard on CPU. The registration checks did not exercise the full C initialization path.

The controller recorded release and zero assignments within its deadline. A separate session and usage check found no active sessions, zero assignments and zero usage rate. The campaign monitor was cancelled under the stop-on-failure rule. No subsequent model work was run.
