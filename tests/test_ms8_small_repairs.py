"""CPU-only fixture checks. All candidate execution belongs to the WASI guest."""

from dataclasses import astuple
from textwrap import indent

import pytest

from scripts.ms8_small_repairs import cases
from scripts.ms8_wasi import ASSETS, grade

PANEL = cases()


def test_panel_shape():
    assert isinstance(PANEL, tuple)
    assert [r.difficulty for r in PANEL] == ['easy'] * 8 + ['medium'] * 8 + ['hard'] * 8
    assert len({r.key for r in PANEL}) == 24
    for repair in PANEL:
        assert all(isinstance(s, str) and s.strip() for s in astuple(repair))
        assert len(repair.hidden.splitlines()) >= 2
        for line in (repair.public + '\n' + repair.hidden).splitlines():
            assert line.startswith('assert candidate(')


@pytest.mark.parametrize('repair', PANEL, ids=lambda r: r.key)
def test_repair_in_wasi(repair):
    public = 'def check(candidate):\n' + indent(repair.public, '    ') + '\n'
    full = public + indent(repair.hidden, '    ') + '\n'
    assert grade(repair.starter, public, repair.entry, ASSETS) == 'assertion'
    assert grade(repair.solution, full, repair.entry, ASSETS) == 'pass'
    assert grade(repair.mutant, public, repair.entry, ASSETS) == 'pass'
    assert grade(repair.mutant, full, repair.entry, ASSETS) == 'assertion'
