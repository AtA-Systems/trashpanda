"""Offline checks; the pinned replay runs only where inputs are present."""

import json
import sys
from pathlib import Path

import pytest

from scripts import s18_human as human

pytestmark = pytest.mark.acceptance


def row(key):
    return dict(id=str(key), source='wikipedia', question='¿Dónde?', context='📚 café',
                answers=[dict(answer_start=2, text='café')])


@pytest.mark.parametrize('start,text', [(3, 'café'), (2, 'cafe'), (-4, 'caf'), (2, ''), (True, ' ')])
def test_every_span_must_match(start, text):
    item = row(0)
    assert human.valid(item)
    item['answers'].append(dict(answer_start=start, text=text))
    assert not human.valid(item)


def test_bounded_order_independent_sample():
    rows = [row(i) for i in range(120)] + [dict(row(120), answers=[])]
    chosen, stats = human.sample(rows, 'es')
    assert human.sample(reversed(rows), 'es') == (chosen, stats)
    assert stats['rejected'] == 1
    assert len({r['id'] for r in chosen}) == 100
    assert all(r['use'] == human.USE for r in chosen)
    assert len(human.sample(rows[:3], 'es')[0]) == 3
    with pytest.raises(ValueError, match='repeated'):
        human.sample([row(1), row(1)], 'es')


def test_corrupt_cache_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(human, 'RUN', tmp_path)
    (tmp_path / 'raw').mkdir()
    (tmp_path / 'raw/es-dev.json').write_bytes(b'{}')
    with pytest.raises(ValueError, match='checksum'):
        human.load('es-dev.json', 'unused', False, {})


def test_pinned_replay(tmp_path, monkeypatch):
    raw = human.RUN / 'raw'
    if not all((raw / name).exists() for name in human.PINS):
        pytest.skip('optional pinned inputs not downloaded')
    pytest.importorskip('pyarrow')
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'raw').symlink_to(raw.resolve(), target_is_directory=True)
    monkeypatch.setattr(human, 'RUN', run)
    monkeypatch.setattr(human, 'BANK', tmp_path / 'bank')
    monkeypatch.setattr(sys, 'argv', ['s18_human.py'])
    human.main()
    manifest = json.loads((run / 'manifest.json').read_bytes())
    assert manifest['english_original_exact_rows'] == 10570
    for lang, digest in {
        'es': 'b2a0779f4e1089be4169a46f87d9e271643d4962ed623c419d31a1adec2b38c9',
        'en': 'e524287db883f05c129eb818fc0e9a3eec4a71b7676617ffbce6fddd338a6100',
    }.items():
        data = Path(manifest['outputs'][lang]['path']).read_bytes()
        assert human.sha(data) == digest
        assert len(data.splitlines()) == 100
        for line in data.splitlines():
            item = json.loads(line)
            for a in item['answers']:
                start = a['answer_start']
                assert item['context'].startswith(a['text'], start)
