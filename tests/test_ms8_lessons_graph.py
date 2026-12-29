"""Validate lesson structure on the host; run candidates only inside WASI."""

import ast
from textwrap import indent

import pytest

from scripts.ms8_lessons_graph import cases
from scripts.ms8_wasi import ASSETS, grade

LESSONS = cases()


def test_collection():
    assert isinstance(LESSONS, tuple)
    assert len(LESSONS) == len({row[0] for row in LESSONS}) == 40
    for row in LESSONS:
        assert isinstance(row, tuple) and len(row) == 5
        assert all(isinstance(field, str) and field.strip() for field in row)


@pytest.mark.parametrize('lesson', LESSONS, ids=[row[0] for row in LESSONS])
def test_repair(lesson):
    entry, _, starter, solution, checks = lesson
    assert entry.startswith('gr_')
    signatures = []
    for source in (starter, solution):
        function, = ast.parse(source).body
        assert isinstance(function, ast.FunctionDef) and function.name == entry
        signatures.append(ast.dump(function.args))
    assert signatures[0] == signatures[1]
    assert len(checks.splitlines()) >= 3
    for line in checks.splitlines():
        assert line.startswith('assert candidate(')
        assertion, = ast.parse(line).body
        assert isinstance(assertion, ast.Assert)
    tests = 'def check(candidate):\n' + indent(checks, '    ')
    assert grade(starter, tests, entry, ASSETS) == 'assertion'
    assert grade(solution, tests, entry, ASSETS) == 'pass'
