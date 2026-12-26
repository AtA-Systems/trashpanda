"""Validate lesson structure locally; execute candidate programs only in WASI."""

import ast
from textwrap import indent

import pytest

from scripts import ms8_wasi
from scripts.ms8_lessons_math import cases

LESSONS = cases()


def test_catalogue():
    assert isinstance(LESSONS, tuple)
    assert len(LESSONS) == len({row[0] for row in LESSONS}) == 40
    for record in LESSONS:
        assert isinstance(record, tuple) and len(record) == 5
        assert all(isinstance(s, str) and s.strip() for s in record)


@pytest.mark.parametrize('entry,spec,starter,solution,checks', LESSONS, ids=[r[0] for r in LESSONS])
def test_repair(entry, spec, starter, solution, checks):
    assert entry.startswith('nm_')
    signatures = []
    for source in (starter, solution):
        function, = ast.parse(source).body
        assert isinstance(function, ast.FunctionDef) and function.name == entry
        signatures.append(ast.dump(function.args))
    assert signatures[0] == signatures[1]
    lines = checks.splitlines()
    assert len(lines) >= 3
    assert all(line.startswith('assert candidate(') for line in lines)
    tests = 'def check(candidate):\n' + indent(checks, '    ')
    assert ms8_wasi.grade(starter, tests, entry, ms8_wasi.ASSETS) == 'assertion'
    assert ms8_wasi.grade(solution, tests, entry, ms8_wasi.ASSETS) == 'pass'
