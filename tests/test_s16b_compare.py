"""Synthetic JSON only: no training, model imports or saved experiment inputs."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.acceptance


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 's16b_compare.py'


def _routes(source, successes=()):
    routes = {}
    for dst in ('en', 'es'):
        flags = [(dst, i) in successes for i in range(32)]
        counts = dict(flags=flags, pairs=32, both_correct=sum(flags))
        if source != 'structured':
            counts.update(structured_pairs=0, structured_both_correct=0)
        routes[f'{source}->{dst}'] = counts
    return routes


def _input(step):
    groups = ('one', 'early', 'late', 'variables')
    refs, fits = {}, {}
    for parent in ('13100', '13101', '13102'):
        installed = {}
        refs[parent] = dict(installed=installed, structured={g: _routes('structured') for g in groups})
        for lang in ('en', 'es'):
            installed[lang] = {g: {'C': dict(routes=_routes(lang, [('en', 0)]))} for g in groups}
            for width in (64, 128, 256, 512):
                panel = {}
                fits[f'{parent}-{lang}-{width}'] = dict(terminal=panel)
                for group in groups:
                    wins = []
                    if parent == '13100' and group == 'one':
                        if lang == 'en' and width == 64:
                            wins = [('en', 0)] if step == 4500 else [('es', 0), ('es', 1)]
                        if lang == 'es' and width == 128 and step == 4500:
                            wins = [('es', 1)]
                        if lang == 'es' and width == 512:
                            wins = [('en', int(step == 5000))]
                    panel[group] = dict(C=dict(routes=_routes(lang, [('es', 2)])),
                                        N=dict(routes=_routes(lang)), control=dict(routes=_routes(lang)),
                                        P=dict(routes=_routes(lang, wins), families=['VQ', 'VF'] * 16))
    return dict(step=step, split='val', references=refs, fits=fits)


def _run(tmp_path, before, after):
    paths = [tmp_path / name for name in ('before.json', 'after.json', 'output.json')]
    for path, data in zip(paths[:2], (before, after), strict=True):
        path.write_text(json.dumps(data))
    return subprocess.run([sys.executable, SCRIPT, *paths], cwd=tmp_path, capture_output=True, text=True)


def test_comparison_cli(tmp_path):
    process = _run(tmp_path, _input(4500), _input(5000))
    assert process.returncode == 0, process.stderr
    output = (tmp_path / 'output.json').read_text()
    assert 'flags' not in output and len(output) < 10000
    result = json.loads(output)
    assert result['installed']['overall'] == dict(pairs=1536, C=1/64)
    assert result['overall']['pairs'] == 6144
    assert result['overall']['P'] == dict(gains=3, losses=3, improved=1, declined=1, tied=22)
    assert result['by_width']['64']['4500'] == dict(C=1/64, N=0, P=1/1536)
    assert result['by_width']['64']['5000']['P'] == 2/1536
    assert result['by_language']['es']['5000']['P'] == 1/3072
    assert result['by_language_width']['en']['64']['P'] == dict(
        gains=2, losses=1, improved=1, declined=0, tied=2)


@pytest.mark.parametrize('error', ['split', 'step', 'reference', 'fit', 'snapshot', 'group',
                                   'condition', 'decoder', 'length', 'type', 'count', 'structured', 'order'])
def test_invalid_input(tmp_path, error):
    after = _input(5000)
    fit = after['fits']['13100-en-64']
    panel = fit['terminal']['early']
    routes = panel['P']['routes']
    counts = routes['en->es']
    if error == 'split':
        after['split'] = 'test'
    elif error == 'step':
        after['step'] = 4500
    elif error == 'reference':
        after['references']['13100']['installed']['en']['one'] = {}
    elif error == 'fit':
        del after['fits']['13102-es-512']
    elif error == 'snapshot':
        fit['matched'] = {}
    elif error == 'group':
        del fit['terminal']['late']
    elif error == 'condition':
        del panel['N']
    elif error == 'decoder':
        del routes['en->en']
    elif error == 'length':
        counts['flags'].pop()
    elif error == 'type':
        counts['flags'][0] = 0
    elif error == 'count':
        counts['both_correct'] = 1
    elif error == 'structured':
        counts['structured_pairs'] = 1
    elif error == 'order':
        panel['P']['families'].reverse()
    process = _run(tmp_path, _input(4500), after)
    assert process.returncode == 2 and 'error:' in process.stderr
    assert not (tmp_path / 'output.json').exists()
