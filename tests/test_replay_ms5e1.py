"""Post-run checks using only the committed scalar traces, never the learned models."""
import gzip
import json
from pathlib import Path

import pytest

from scripts import ms5e1_report as audit


ARCHIVE = Path('reports/cognition/ms5e1-traces.json.gz')
PLAN = '3f05c6862f5de2b515d92f2e86881c65ddb83ea9469cb7cb10709e2213ae134f'


def test_retained_conformance():
    data = ARCHIVE.read_bytes()
    report = audit.replay(data)
    assert report == audit.read(ARCHIVE.with_name('ms5e1.json'))
    assert report['freeze'] == PLAN and report['passed']
    for seed, start in report['starts'].items():
        assert start['counts'] == dict(core_calls=1156, counterexamples=18, fields=212,
            joint=212, legacy_rejections=94 if seed == '18001' else 0, lookups=126,
            reader=160, reasoner=160, requests=1030, restored=160, scripted=212, scripted_lookups=112)
    bundle = json.loads(gzip.decompress(data))
    tags = bundle['plan']['cases']
    raw = bundle['raw']
    for seed, blocks in raw.items():
        assert blocks['reader'] == blocks['restored']
        for i in range(2):
            for name in ('original_reader', 'reader', 'restored', 'original_reasoner', 'reasoner'):
                logs = blocks[name]['traces'][i::2]
                rejected = [r for r in logs if r['error'] is not None]
                assert len(rejected) == (47 if seed == '18001' and 'reasoner' in name else 0)
                assert all(r['error'] == 'invalid_answer' for r in rejected)
                assert len(logs) == 80 and all(r['lookups'] == 0 and r['core_calls'] == 1 for r in logs)
            scripted = blocks['scripted']['traces'][i::2]
            assert len(scripted) == 106 and sum(r['lookups'] for r in scripted) == 56
            for name in ('wrong_object', 'wrong_color'):
                hits = [t for t, row in zip(scripted, tags, strict=True) if row['tag'].endswith('/'+name)]
                assert len(hits) == 3
                for t in hits:
                    hit, = t['responses']
                    assert hit['kind'] == 'hit' and [hit['object'], hit['color']] != t['dispatches'][0]
                    assert t['steps'][1]['state'] == hit


def test_restoration_cannot_be_replaced_by_an_assertion():
    data = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    data['raw']['18001']['restored']['traces'][0]['event']['values'] = '0'*64
    with pytest.raises(ValueError, match='changed event'):
        audit.replay(gzip.compress(json.dumps(data).encode(), compresslevel=1))


def test_separate_block_log_is_checked_when_supplied(tmp_path):
    logs = tmp_path/'18001'
    logs.mkdir()
    (logs/'original_reader.json').write_text('{}')
    with pytest.raises(ValueError, match='block log mismatch'):
        audit.replay(ARCHIVE.read_bytes(), tmp_path)


def test_repeated_lookup_is_scored_as_failure_not_dropped():
    data = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    tr = data['raw']['18001']['scripted']['traces'][0]
    tr['actions'][1] = tr['actions'][0]
    tr.update(error='repeated_lookup', outputs=None, answer=None)
    result = audit.replay(gzip.compress(json.dumps(data).encode(), compresslevel=1))
    start = result['starts']['18001']
    assert not result['passed'] and not start['passed']
    assert start['counts']['scripted'] == 212 and start['counts']['joint'] == 211
    assert start['failures'][0][:3] == ['scripted', 0, 'en']
