"""Prompt checks on the host; all issue programs run exclusively in WASI."""

import pytest

from scripts import ms8_cases, ms8_repair, ms8_wasi
from scripts.ms8_traincases import answer, cases


@pytest.mark.unit
def test_fixed_split():
    panel = cases()
    assert isinstance(panel, tuple) and len(panel) == 36
    assert [c.key for c in panel[:32]] == [
        "studio-tally",
        "printer-spool",
        "audit-mask",
        "shift-bell",
        "meter-wrap",
        "banner-slots",
        "rack-fit",
        "feed-preview",
        "ledger-cents",
        "patchbay",
        "quiz-key",
        "sensor-latch",
        "mail-thread",
        "label-lanes",
        "radio-frame",
        "policy-bits",
        "booth-calendar",
        "stencil-blend",
        "batch-trace",
        "poster-ratio",
        "release-gate",
        "pantry-lots",
        "query-fields",
        "arena-overtime",
        "catalog-enrich",
        "tool-argv",
        "kiosk-fallback",
        "survey-weight",
        "vendor-table",
        "trial-buckets",
        "dock-heading",
        "trace-indent",
    ]
    assert [c.key for c in panel[32:]] == [
        "playlist-fade",
        "dispatch-ties",
        "telemetry-delta",
        "review-quorum",
    ]
    keys = {c.key for c in panel}
    assert len(keys) == 36 and keys.isdisjoint(c.key for c in ms8_cases.cases())
    assert (
        len(
            {
                ms8_repair.request(c, s)
                for c in panel[:32]
                for s in ("plain", "negative")
            }
        )
        == 64
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", cases(), ids=lambda c: c.key)
def test_pair(case):
    assert len(case.files) == 2 and list(case.solution) == list(case.files)
    assert all(case.files[k] != case.solution[k] for k in case.files)
    assert case.negative.startswith(("Never ", "Do not "))
    assert case.plain.partition(". ")[2] == case.negative.partition(". ")[2] != ""
    for style in ("plain", "negative"):
        prompt = ms8_repair.request(case, style)
        assert ms8_repair.messages(case, style) == [{"role": "user", "content": prompt}]
        assert case.public in prompt and case.hidden.strip() not in prompt
    text = answer(case)
    assert text == "\n".join(f"```python\n{src}```" for src in case.solution.values())
    assert ms8_repair.parse(case, text) == case.solution


@pytest.mark.acceptance
@pytest.mark.parametrize("case", cases(), ids=lambda c: c.key)
def test_wasi_repair(case):
    pytest.importorskip("wasmtime")
    if not (ms8_wasi.ASSETS / "python.zip").exists():
        pytest.skip("requires local CPython WASI archive")
    assert (
        ms8_wasi.grade(
            ms8_cases.package(case.files),
            ms8_cases.checks(case, False),
            "candidate",
            ms8_wasi.ASSETS,
        )
        == "assertion"
    )
    assert ms8_repair.verdict(case, answer(case), hidden=True) == "pass"
