"""Validate lesson shape locally and grade both programs only inside WASI."""

import ast
from textwrap import indent

import pytest

from scripts import ms8_wasi
from scripts.ms8_lessons_text import cases

LESSONS = cases()


def test_inventory():
    assert isinstance(LESSONS, tuple)
    assert len(LESSONS) == len({row[0] for row in LESSONS}) == 40
    for row in LESSONS:
        assert isinstance(row, tuple) and len(row) == 5
        assert all(isinstance(field, str) and field.strip() for field in row)


@pytest.mark.parametrize('lesson', LESSONS, ids=lambda row: row[0])
def test_lesson(lesson):
    entry, _, starter, solution, checks = lesson
    assert entry.startswith('tx_')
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
    assert ms8_wasi.grade(starter, tests, entry, ms8_wasi.ASSETS) == 'assertion'
    assert ms8_wasi.grade(solution, tests, entry, ms8_wasi.ASSETS) == 'pass'
