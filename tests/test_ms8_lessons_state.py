"""Validate lesson structure locally and run candidate code only in WASI."""

import ast
from textwrap import indent

import pytest

from scripts.ms8_lessons_state import cases
from scripts.ms8_wasi import ASSETS, grade

LESSONS = cases()


def test_collection():
    assert isinstance(LESSONS, tuple)
    assert len(LESSONS) == len({row[0] for row in LESSONS}) == 40
    for row in LESSONS:
        assert isinstance(row, tuple) and len(row) == 5
        assert all(isinstance(field, str) and field.strip() for field in row)


@pytest.mark.parametrize('entry,spec,starter,solution,checks', LESSONS,
                         ids=[row[0] for row in LESSONS])
def test_lesson(entry, spec, starter, solution, checks):
    assert entry.startswith('st_')
    signatures = []
    for source in (starter, solution):
        fn, = ast.parse(source).body
        assert isinstance(fn, ast.FunctionDef) and fn.name == entry
        signatures.append(ast.dump(fn.args))
    assert signatures[0] == signatures[1]
    lines = checks.splitlines()
    assert len(lines) >= 3
    assert all(line.startswith('assert candidate(') for line in lines)
    statements = ast.parse(checks).body
    assert len(statements) == len(lines)
    assert all(isinstance(stmt, ast.Assert) for stmt in statements)
    tests = 'def check(candidate):\n' + indent(checks, '    ')
    assert grade(starter, tests, entry, ASSETS) == 'assertion'
    assert grade(solution, tests, entry, ASSETS) == 'pass'
