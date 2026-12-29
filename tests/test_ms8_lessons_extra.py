from textwrap import indent

import pytest

from scripts import ms8_wasi
from scripts.ms8_lessons_extra import cases


def test_lesson_contract():
    lessons = cases()
    assert isinstance(lessons, tuple) and len(lessons) == 12
    assert len({lesson[0] for lesson in lessons}) == 12
    for lesson in lessons:
        assert isinstance(lesson, tuple) and len(lesson) == 5
        assert all(isinstance(field, str) and field.strip() for field in lesson)
        entry, _, starter, solution, checks = lesson
        assert entry.startswith('ex_') and entry.isidentifier()
        assert starter.startswith(f'def {entry}(')
        assert starter.splitlines()[0] == solution.splitlines()[0]
        assert sum(line.startswith('assert candidate(') for line in checks.splitlines()) >= 3


@pytest.mark.parametrize('lesson', cases(), ids=lambda lesson: lesson[0])
def test_lesson_wasi(lesson):
    entry, _, starter, solution, checks = lesson
    tests = 'def check(candidate):\n' + indent(checks, '    ') + '\n'
    assert ms8_wasi.grade(starter, tests, entry, ms8_wasi.ASSETS) == 'assertion'
    assert ms8_wasi.grade(solution, tests, entry, ms8_wasi.ASSETS) == 'pass'
