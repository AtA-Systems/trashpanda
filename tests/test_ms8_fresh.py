"""Fixture and prompt checks; guest source runs only via the WASI grader."""

import ast

import pytest

from scripts import ms8_repair as repair
from scripts.ms8_cases import Case, checks
from scripts.ms8_cases import cases as legacy_cases
from scripts.ms8_fresh import cases

CASES = cases()


def _api(source):
    return {
        fn.name: ast.dump(fn.args)
        for fn in ast.parse(source).body
        if isinstance(fn, ast.FunctionDef)
    }


def _reply(files):
    return "\n".join(f"```python\n{body}```" for body in files.values())


@pytest.mark.unit
def test_fresh_panel():
    assert len(CASES) == len({case.key for case in CASES}) == 12
    assert len({tuple(case.files) for case in CASES}) == 12
    assert not {case.key for case in CASES}.intersection(c.key for c in legacy_cases())
    assert (
        len({repair.request(c, s) for c in CASES for s in ("plain", "negative")}) == 24
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.key)
def test_pair(case):
    assert isinstance(case, Case)
    assert case.plain.startswith("You must ")
    assert case.negative.startswith(("Never ", "Do not "))
    assert case.plain.split(". ", 1)[1] == case.negative.split(". ", 1)[1]
    assert len(case.files) == 2 and list(case.files) == list(case.solution)
    for name, starter in case.files.items():
        assert f"from {name} import " in case.public
        assert starter != case.solution[name]
        assert _api(starter) == _api(case.solution[name]) != {}
    assert sum(len(s.encode()) for s in case.solution.values()) < 900
    assert repair.parse(case, _reply(case.solution)) == case.solution
    assert checks(case, True).startswith(checks(case, False))
    for style in ("plain", "negative"):
        prompt = repair.request(case, style)
        assert repair.messages(case, style) == [{"role": "user", "content": prompt}]
        assert getattr(case, style) in prompt and prompt.endswith(case.public)
        assert case.hidden.strip() not in prompt
        assert all(body not in prompt for body in case.solution.values())


@pytest.fixture(scope="module")
def guest():
    pytest.importorskip("wasmtime")
    if not (repair.ASSETS / "python.zip").exists():
        pytest.skip("WASI Python archive unavailable")
    return repair.verdict


@pytest.mark.acceptance
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.key)
def test_guest(case, guest):
    assert guest(case, _reply(case.files)) == "assertion"
    reference = _reply(case.solution)
    assert guest(case, reference) == "pass"
    assert guest(case, reference, hidden=True) == "pass"


@pytest.mark.acceptance
@pytest.mark.parametrize(
    "key,old,new",
    [
        ("handle-unwind", "raise first", "raise type(first)()"),
        ("observer-once", "entry is target", "entry == target"),
        (
            "sparse-image",
            "out = paint(start, size, patches)",
            "out = paint(start, size, patches)\n    if None not in out: fetch(start, size)",
        ),
        ("strided-blit", "i < 0 or i >= len(buf)", "i >= len(buf)"),
        (
            "build-frontier",
            "tuple(job for job in graph",
            "tuple(job for job in sorted(graph)",
        ),
        (
            "glob-policy",
            "token in ('*',parts[i])",
            "token.lower() in ('*',parts[i].lower())",
        ),
        ("peak-meter", "if result and result[-1]", "if False and result[-1]"),
        ("ballot-transfer", "2*votes[top] > sum", "2*votes[top] >= sum"),
        ("editor-anchors", "position <= b", "position == a or position == b"),
        ("dma-wrap", "chunk = data[i:i+n]", "chunk = bytes(buf[i:i+n])"),
        ("outline-graft", "not 0 <= gap <=", "not gap <="),
        ("lazy-interleave", "y[0] < x[0]", "not x[0] < y[0]"),
    ],
)
def test_hidden_rejects_public_passing_regression(key, old, new, guest):
    case = next(c for c in CASES if c.key == key)
    reference = _reply(case.solution)
    assert reference.count(old) == 1
    mutant = reference.replace(old, new)
    assert guest(case, mutant) == "pass"
    assert guest(case, mutant, hidden=True) == "assertion"
