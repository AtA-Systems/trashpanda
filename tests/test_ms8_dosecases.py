"""Check validation split on the host; execute issue programs only inside WASI."""

from dataclasses import replace

import pytest

from scripts import ms8_cases, ms8_fresh, ms8_repair, ms8_traincases, ms8_wasi
from scripts.ms8_dosecases import cases


def prompts(panel):
    return {
        ms8_repair.request(case, style)
        for case in panel
        for style in ("plain", "negative")
    }


@pytest.mark.unit
def test_validation_split():
    panel = cases()
    assert isinstance(panel, tuple)
    keys = [case.key for case in panel]
    assert keys == [
        "log-runs",
        "console-tabs",
        "workspace-path",
        "sheet-range",
        "tile-recency",
        "switch-settle",
        "profile-gaps",
        "carton-digit",
        "quota-shares",
        "dial-prefix",
        "label-wrap",
        "sample-bins",
    ]
    requests = prompts(panel)
    assert len(set(keys)) == 12 and len(requests) == 24
    for source in (ms8_traincases, ms8_cases, ms8_fresh):
        other = source.cases()
        assert set(keys).isdisjoint(case.key for case in other)
        assert requests.isdisjoint(prompts(other))


@pytest.mark.unit
@pytest.mark.parametrize("case", cases(), ids=lambda c: c.key)
def test_validation_pair(case):
    assert len(case.files) == 2 and list(case.files) == list(case.solution)
    assert all(case.files[name] != case.solution[name] for name in case.files)
    assert case.negative.startswith(("Never ", "Do not "))
    assert case.plain.partition(". ")[2] == case.negative.partition(". ")[2] != ""
    for request in prompts([case]):
        assert case.public in request and case.hidden.strip() not in request
    assert ms8_repair.parse(case, ms8_traincases.answer(case)) == case.solution


@pytest.mark.acceptance
@pytest.mark.parametrize("case", cases(), ids=lambda c: c.key)
def test_wasi_validation(case):
    pytest.importorskip("wasmtime")
    if not (ms8_wasi.ASSETS / "python.zip").exists():
        pytest.skip("requires local CPython WASI archive")
    starter = ms8_traincases.answer(replace(case, solution=case.files))
    answer = ms8_traincases.answer(case)
    assert ms8_repair.verdict(case, starter) == "assertion"
    assert ms8_repair.verdict(case, answer) == "pass"
    assert ms8_repair.verdict(case, answer, hidden=True) == "pass"
