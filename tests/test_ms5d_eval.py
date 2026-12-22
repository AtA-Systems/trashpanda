"""Only tiny synthetic fixtures: no snapshots, trained modules or reserved panels."""
import json

import pytest
import torch

from scripts import ms5d_eval as d
from scripts.ms5d_design import twins
from tests.test_ms5c1_eval import Core, Reader, inputs


def fixture():
    system = Reader()
    system.labels = ['', '<end>', *map(str, range(2, 10))]
    _, batch, _ = inputs()
    text = dict(en='A', es='B')
    panel = {'direct': [dict(answer=('5',), transitive='5', text=dict(en='5', es='6'),
                             passage=text, question=text)]}
    cores = dict(early=Core(), selected=Core(), final=Core())
    for i, core in enumerate(cores.values(), 1):
        core.offset.fill_(i)
    expected = dict(c4='b'*64, partners=d._partners(system), reader=d.pin(d.fingerprint(system.parts['core'])))
    return system, cores, system, panel, {'direct': batch['test']}, expected


def test_physical_swap_and_controls():
    args = fixture()
    system, cores, _, _, _, expected = args
    original = system.parts['core']
    details, errors, states = d.collect(*args)
    assert original is system.parts['core'] and original.calls == 6
    assert cores['selected'].calls == 6  # supplied + two normal, then query-only
    assert cores['early'].calls == cores['final'].calls == 1
    assert set(states) == set(d.STATE_KEYS) and expected.items() <= states.items()
    block = details['direct']
    assert block['deletions'] == {}
    assert [block[k]['gold'][0][0] for k in ('reader', 'early', 'selected', 'final', 'query_only', 'blank')] == [6, 7, 8, 9, 5, 0]
    for lang in d.LANGS:
        assert block['reader'][lang][0]['codes'] == [5, 1, 0, 0, 0]
        assert block['selected'][lang][0]['codes'] == [7, 1, 0, 0, 0]
        assert block['query_only'][lang][0]['grid'][:-1] == [[0]*8]*7
        assert block['blank'][lang][0]['text'] == dict(en=None, es=None)
    assert errors['direct'] == {k: dict(en=0, es=0) for k in ('reader', 'selected')}


@pytest.mark.parametrize('failure,reason', [('tokens', 'replay'), ('wire', 'packed event'),
                                             ('partner', 'partner drift'), ('input', 'input drift'),
                                             ('calls', 'unpack')])
def test_fail_closed_and_restore(failure, reason):
    args = fixture()
    system, cores, _, _, batches, _ = args
    original, read = system.parts['core'], system.read

    def tamper(*args):
        core = system.parts['core']
        if core is cores['selected'] and failure == 'wire':
            # Change bytes without changing IDs or validity.
            def drift(module, args):
                args[0].values[:, 0].mul_(0.75)
            with core.register_forward_pre_hook(drift, prepend=True):
                return read(*args)
        result = read(*args)
        if core is original and original.calls > 3 and failure == 'tokens':
            result['en'] = torch.tensor([[5, d.EOS, 0]])
        if core is cores['selected']:
            if failure == 'partner':
                system.parts['enc_en'].register_buffer('extra', torch.tensor(1))
            if failure == 'input':
                batches['direct']['passage_en'][0, 0, 0] = 4
            if failure == 'calls':
                read(*args)
        return result

    system.read = tamper
    with pytest.raises(ValueError, match=reason):
        d.collect(*args)
    assert system.parts['core'] is original
    assert not cores['selected']._forward_hooks and not cores['selected']._forward_pre_hooks


def test_synthetic_panel_round_trip_and_integrity():
    panel = {}
    for family in d.FAMILIES:
        order = [2, 0, 1] if family == 'reconnect' else [1, 0]
        names = {x: 'Synthetic'+x for x in 'ABCDE'}
        pair = twins(family, names, order, 'older', False, False, False)
        panel[family] = [dict(row, order=order) for row, _, _ in pair]*64
    data = json.loads(json.dumps(panel))
    assert d.restore_panel(data) == panel
    data['edge'][0]['transitive'] = data['edge'][1]['transitive']
    with pytest.raises(ValueError, match='oracle'):
        d.restore_panel(data)
    data['edge'][0] = panel['edge'][0]
    data['reconnect'][0]['order'] = [0, 0, 2]
    with pytest.raises(ValueError, match='fact order'):
        d.restore_panel(data)


def test_deletions_follow_original_roles_and_pack_left():
    labels = ['', '<end>', 'AB', 'BC', 'DE', 'Q']
    de, ab, bc, query = [(x, *(['']*7)) for x in ('DE', 'AB', 'BC', 'Q')]
    row = dict(order=[2, 0, 1], facts=[de, ab, bc], query=query)
    for i, expected in enumerate(([4, 3], [4, 2], [2, 3])):
        fields = d.deletion_fields([row, None], i, labels)
        assert fields[0, :, 0].tolist() == [*expected, 0, 0, 0, 0, 0, 5]


def test_runner_custody_and_no_overwrite(tmp_path, monkeypatch):
    system, cores, tok, panel, batches, state = fixture()
    out = tmp_path/'out'
    fit = dict(pins={'stream': 'synthetic'})
    locked = {'1': 50000}
    d.write(tmp_path/'fit.json', fit)
    d.write(tmp_path/'confirmation.json', panel)
    d.write(tmp_path/'pins.json', dict(trainer=fit['pins'], confirmation=d.pin(panel)))
    monkeypatch.setattr(d, 'SEEDS', (1,))
    monkeypatch.setattr(d, 'FAMILIES', ('direct',))
    monkeypatch.setattr(d, 'c4_receipt', lambda: dict(states={'1': state['c4']}))
    monkeypatch.setattr(d, 'readers', lambda *_: (dict(labels=system.labels), tok, {'1': system}, {'1': state}))
    monkeypatch.setattr(d, 'restore_panel', lambda data: data)
    monkeypatch.setattr(d, 'encode_rows', lambda *_: batches['direct'])
    monkeypatch.setattr(d.train, 'lock', lambda _: locked)
    monkeypatch.setattr(d.train, 'selection', lambda _: locked)
    monkeypatch.setattr(d.train, 'load_core', lambda _, s, step: cores[{50000:'selected', 200000:'final'}[step]])
    paths = [tmp_path]*5 + [out]
    d.run('preflight', *paths)
    marker = tmp_path/'score-started.json'
    assert not marker.exists() and not out.exists() and system.parts['core'].calls == 0
    def before_first_call(module, args):
        assert marker.read_bytes() == (out/'started.json').read_bytes()
    with system.parts['core'].register_forward_pre_hook(before_first_call):
        d.run('score', *paths)
    receipt, _, details = d.verify(out, tmp_path, tmp_path)
    assert receipt['weights'] == locked and cores['selected'].calls == 6
    assert details['1']['direct']['early']['gold'] == details['1']['direct']['selected']['gold']
    with pytest.raises(FileExistsError):
        d.run('score', *paths)
    with pytest.raises(FileExistsError, match='score-started'):
        d.run('score', *paths[:-1], tmp_path/'another-out')
    assert system.parts['core'].calls == 6 and cores['selected'].calls == 6
    marker.write_text('{}')
    with pytest.raises(ValueError, match='score marker'):
        d.verify(out, tmp_path, tmp_path)
    marker.write_bytes((out/'started.json').read_bytes())
    (out/'1.json').write_text('{}')
    with pytest.raises(ValueError, match='wrong input'):
        d.verify(out, tmp_path, tmp_path)
    (tmp_path/'confirmation.json').write_text(json.dumps({'direct': []}))
    with pytest.raises(ValueError, match='sealed pin'):
        d.verify(out, tmp_path, tmp_path)
