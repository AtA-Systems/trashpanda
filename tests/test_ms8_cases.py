"""Structural checks on fixture data; all fixture execution stays in WASI."""

import ast
import keyword

import pytest

from scripts import ms8_wasi as wasi
from scripts.ms8_cases import cases, checks, package

CASES = cases()


@pytest.mark.unit
def test_distinct_issues():
    assert len(CASES) == len({c.key for c in CASES}) == 12
    assert len({c.plain for c in CASES}) == 12
    assert len({tuple(c.files.items()) for c in CASES}) == 12


def _api(source):
    return {
        node.name: ast.dump(node.args)
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
    }


@pytest.mark.unit
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.key)
def test_pair_contract(case):
    # The lead is a paraphrase, not an isolated token intervention.
    assert case.plain.startswith("You must ")
    assert case.negative.startswith(("Do not ", "Never ", "No "))
    assert case.plain.split(". ", 1)[1] == case.negative.split(". ", 1)[1]
    assert len(case.files) == 2
    assert list(case.files) == list(case.solution)
    for name, starter in case.files.items():
        assert name.isidentifier() and not keyword.iskeyword(name)
        fix = case.solution[name]
        assert starter != fix
        assert _api(starter) == _api(fix) != {}
        assert f"from {name} import " in case.public
    # Conservative byte budget for the two complete bodies, leaving room for framing.
    assert sum(len(body.encode()) for body in case.solution.values()) < 900
    assert "assert " in case.public and "assert " in case.hidden
    assert case.hidden.strip() not in checks(case, False)
    assert checks(case, True).startswith(checks(case, False))


@pytest.mark.acceptance
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.key)
def test_guest_verdicts(case):
    pytest.importorskip("wasmtime")
    if not (wasi.ASSETS / "python.zip").exists():
        pytest.skip("run python3 scripts/ms8_wasi.py setup first")

    def verdict(files, hidden):
        return wasi.grade(
            package(files), checks(case, hidden), "candidate", wasi.ASSETS
        )

    assert verdict(case.files, False) == "assertion"
    assert verdict(case.solution, False) == "pass"
    assert verdict(case.solution, True) == "pass"
