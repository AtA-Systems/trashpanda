"""Synthetic JSON only; run the portable CLI without importing any scoring code."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.acceptance

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 's16b_summary.py'
TASKS = ('one', 'early', 'late', 'variables')
LANGS = ('en', 'es')


def route(condition):
    flags = {'P': [True, False, True, True], 'control': [False, True, True, False],
             'structured': [True, True, False, False]}.get(condition, [False, True, False, True]) * 32
    result = dict(flags=flags, pairs=128, both_correct=sum(flags), correct=2 * sum(flags) + 5, fidelity=250)
    if condition != 'structured':
        result.update(structured_pairs=64, structured_both_correct=32)
    if condition == 'P':
        result['vs_control'] = dict(PQ=dict(pairs=64, P=32, control=32, gains=32, losses=32),
                                    PF=dict(pairs=64, P=64, control=32, gains=32, losses=0))
    return result


def encoder(lang, installed=False):
    report = {}
    for task in TASKS:
        scores = report[task] = {}
        for condition in (('C',) if installed else ('C', 'N', 'P', 'control')):
            scores[condition] = dict(diagnostics=dict(loss=.5, exact_mask=.75, cosine=-.25),
                                     routes={f'{lang}->{dst}': route(condition) for dst in LANGS})
        if not installed:
            scores['P']['families'] = ['PQ', 'PQ', 'PF', 'PF'] * 32
    return report


@pytest.fixture
def panel():
    refs, fits = {}, {}
    for parent in ('13100', '13101', '13102'):
        structured = {t: {f'structured->{d}': route('structured') for d in LANGS} for t in TASKS}
        refs[parent] = dict(structured=structured, installed={l: encoder(l, True) for l in LANGS})
        for lang in LANGS:
            for width in (64, 128, 256, 512):
                fits[f'{parent}-{lang}-{width}'] = dict(terminal=encoder(lang), matched=encoder(lang))
    return dict(split='test', step=5000, generation=12, metadata={'extra': True}, references=refs, fits=fits)


def run(panel, tmp_path):
    source, output = tmp_path / 'input.json', tmp_path / 'output.csv'
    source.write_text(json.dumps(panel), encoding='utf-8')
    proc = subprocess.run([sys.executable, '-I', '-S', SCRIPT, source, output], capture_output=True, text=True)
    return proc, output


def test_cli(panel, tmp_path):
    proc, output = run(panel, tmp_path)
    assert proc.returncode == 0, proc.stderr
    with output.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 24 * 2 * 4 * 2 * 4 + 3 * 4 * (4 + 2) == 1608
    keys = ('parent', 'width', 'tag', 'task', 'direction', 'condition')
    index = {tuple(row[k] for k in keys): row for row in rows}
    assert len(index) == len(rows)
    assert 'flags' not in rows[0] and 'families' not in rows[0]
    p = index['13102', '512', 'matched', 'late', 'es->en', 'P']
    assert [p[k] for k in ('pairs', 'both_correct', 'correct', 'fidelity', 'exact_mask', 'cosine',
                           'structured_pairs', 'structured_both_correct')] == [
        '128', '96', '197', '250', '0.75', '-0.25', '64', '32']
    for family, expected in [('PQ', [64, 32, 32, 32, 32]), ('PF', [64, 64, 32, 32, 0])]:
        assert [int(p[f'{family}_{k}']) for k in ('pairs', 'P', 'control', 'gains', 'losses')] == expected
    installed = index['13100', '', 'installed', 'one', 'en->es', 'C']
    assert installed['PQ_pairs'] == '' and installed['structured_pairs'] == '64'
    structured = index['13101', '', 'structured', 'variables', 'structured->es', '']
    assert structured['both_correct'] == '64' and structured['exact_mask'] == ''


@pytest.mark.parametrize('damage', [
    lambda x: x.update(split='val'), lambda x: x.update(step=4999), lambda x: x.update(generation=11),
    lambda x: x['fits'].pop('13101-es-512'), lambda x: x['fits']['13102-en-64'].pop('matched'),
    lambda x: x['fits']['13100-en-64']['matched']['one']['C']['diagnostics'].update(cosine=.2),
    lambda x: x['references']['13100']['installed']['es'].pop('early'),
    lambda x: x['references']['13102']['structured']['one']['structured->en']['flags'].pop(),
    lambda x: x['scores']['N']['routes'].pop('en->es'),
    lambda x: x['scores']['control']['diagnostics'].update(exact_mask=1.5),
    lambda x: x['scores']['C']['diagnostics'].update(cosine=float('nan')),
    lambda x: x['scores']['P']['families'].__setitem__(0, 'PF'),
    lambda x: x['scores']['P'].update(families=['PF', 'PF', 'PQ', 'PQ'] * 32),
    lambda x: x['route']['flags'].__setitem__(0, 1), lambda x: x['route'].update(pairs=127),
    lambda x: x['route'].update(both_correct=95), lambda x: x['route'].update(correct=225),
    lambda x: x['route'].update(fidelity=257), lambda x: x['route'].update(structured_pairs=63),
    lambda x: x['route'].update(structured_both_correct=31),
    lambda x: x['route']['vs_control']['PQ'].update(gains=31, losses=31),
    lambda x: x['route']['vs_control']['PF'].update(losses=False),
    lambda x: x['route']['vs_control'].pop('PF'),
])
def test_rejects_before_writing(panel, tmp_path, damage):
    scores = panel['fits']['13102-en-256']['matched']['variables']
    damage_context = dict(panel, scores=scores, route=scores['P']['routes']['en->es'])
    damage(damage_context)
    del damage_context['scores'], damage_context['route']
    proc, output = run(damage_context, tmp_path)
    assert proc.returncode == 2 and 'error:' in proc.stderr
    assert not output.exists()
