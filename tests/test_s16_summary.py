"""Offline S16A summary checks using only invented scores."""
import csv
import json
import subprocess
import sys

import pytest

from scripts import s16_summary

pytestmark = pytest.mark.acceptance


@pytest.fixture
def frozen():
    scores = {}
    for parent in (13100, 13101, 13102):
        for width in (64, 128, 256, 512, 1024):
            tags = ['terminal']
            if width != 64:
                tags.append('matched')
            if width == 256:
                tags.append('installed')
            for tag in tags:
                scores[f'{parent}-{width}-{tag}'] = {
                    task: {f'{src}->{dst}': dict(pairs=128, both_correct=0, flags=[False] * 128,
                                                  correct=0, fidelity=256)
                           for src in ('en', 'es', 'structured') for dst in ('es', 'en')}
                    for task in ('variables', 'one', 'early', 'late')}
    return dict(step=3000, evaluation=scores)


def test_cli(frozen, tmp_path):
    frozen.update(history=[{'step': 250, 'loss': 0.5}], plan={'name': 'synthetic'})
    for suffix, wins in [('256-installed', {0, 1}), ('256-terminal', {2}),
                         ('256-matched', {1, 3, 4}), ('128-matched', {0, 2, 3}),
                         ('128-terminal', {0, 2, 3})]:
        score = frozen['evaluation'][f'13101-{suffix}']['late']['es->en']
        score.update(flags=[i in wins for i in range(128)], both_correct=len(wins),
                     correct=128 + len(wins))
    source, dest = tmp_path / 'input.json', tmp_path / 'summary.csv'
    source.write_text(json.dumps(frozen))
    command = [sys.executable, s16_summary.__file__, source, dest]
    subprocess.run(command, check=True, cwd=tmp_path)
    with dest.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 720
    assert set(rows[0]) == {'parent', 'width', 'tag', 'task', 'direction', 'pairs', 'both_correct',
                            'correct', 'fidelity', 'paired_accuracy', 'gains_vs_installed',
                            'losses_vs_installed', 'gains_vs_fresh256', 'losses_vs_fresh256'}
    by_key = {(r['parent'], r['width'], r['tag'], r['task'], r['direction']): r for r in rows}
    assert len(by_key) == 720

    def contrasts(width, tag):
        row = by_key['13101', width, tag, 'late', 'es->en']
        return tuple(int(row[f'{metric}_vs_{ref}']) for ref in ('installed', 'fresh256')
                     for metric in ('gains', 'losses'))

    assert contrasts('128', 'matched') == (2, 1, 2, 2)
    assert contrasts('128', 'terminal') == (2, 1, 2, 0)
    assert contrasts('256', 'installed') == (0, 0, 2, 1)
    assert contrasts('256', 'matched') == (2, 1, 0, 0)
    assert float(by_key['13101', '128', 'matched', 'late', 'es->en']['paired_accuracy']) == 3 / 128

    dest.unlink()
    source.write_text('{"step":3000,' + json.dumps(frozen)[1:])
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode and 'Duplicate' in result.stderr and not dest.exists()


@pytest.mark.parametrize('key', ['step', 'evaluation'])
def test_required_fields(frozen, key):
    del frozen[key]
    with pytest.raises(ValueError, match='step and evaluation'):
        s16_summary.summarize(frozen)


@pytest.mark.parametrize('level', range(1, 5))
def test_exact_coverage(frozen, level):
    obj = frozen
    for key in ('evaluation', '13102-1024-matched', 'variables', 'structured->es')[:level]:
        obj = obj[key]
    obj['unexpected'] = obj.pop(next(iter(obj)))
    with pytest.raises(ValueError):
        s16_summary.summarize(frozen)


@pytest.mark.parametrize('change', [dict(pairs=127), dict(flags=[False] * 127),
                                    dict(flags=[0] * 128), dict(both_correct=1),
                                    dict(correct=129), dict(correct=False), dict(fidelity=257),
                                    dict(fidelity=-1), dict(pairs=128.0),
                                    dict(flags=[True] * 128, both_correct=128, correct=255)])
def test_invalid_counts(frozen, change):
    frozen['evaluation']['13100-64-terminal']['one']['en->es'].update(change)
    with pytest.raises(ValueError, match='13100-64-terminal/one/en->es'):
        s16_summary.summarize(frozen)


def test_wrong_step(frozen):
    frozen['step'] = 2999
    with pytest.raises(ValueError, match='step'):
        s16_summary.summarize(frozen)
