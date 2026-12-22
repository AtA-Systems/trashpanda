"""Symbolic fixtures only; no frozen checkpoint, new task panel or training."""
from copy import deepcopy

import pytest
import torch

from scripts import ms5e0 as e


LABELS = ['', '<end>', 'at', '+', '-', *e.OBJECTS, *e.COLORS, *e.MEANINGS]


def test_contract():
    audit = e.contract(LABELS, e.Codec(len(LABELS)))
    assert audit['hit_grids'] == 96 and audit['query_only_keys'] == 16
    assert audit['untagged_hit_alias'] and audit['empty_miss_alias']
    assert audit['argument_payloads'] == 16


@pytest.mark.parametrize('shape', e.SHAPES)
def test_contrasts(shape):
    rows = e.probes(shape)
    assert len(rows) == 96
    for i in range(0, 96, 3):
        a, b, c = rows[i:i+3]
        assert a['query'] == b['query'] == c['query']
        assert a['question'] == b['question'] == c['question']
        x, y, z = [r['facts'][0] for r in (a, b, c)]
        assert x[2] != y[2] and x[3] == y[3]
        assert x[2] == z[2] and x[3] != z[3]
        assert x[5] == y[5] == z[5] == a['answer'][0]
        assert b['answer'] == c['answer'] == ('not specified',)


def test_reduction_separates_payload_and_lookup():
    grids = {s: e.grid_ids([e.records(r['facts'], r['query']) for r in e.probes(s)], LABELS).tolist()
             for s in e.SHAPES}
    queries = [row[-1] for row in grids['single'][::6]]
    raw = {str(seed): {lang: dict(queries=queries, decoded=[x if lang == 'en' else e.data._ES[x]
                         for x in e.MEANINGS], **deepcopy(grids)) for lang in e.LANGS} for seed in e.SEEDS}
    assert e.summarize(raw, LABELS)['18001']['en']['paired']['joint']['triples'] == 32
    raw['18001']['en']['paired'][0][1] = [0]*8
    cell = e.summarize(raw, LABELS)['18001']['en']['paired']
    assert cell['joint']['triples'] == 31 and cell['lookup']['triples'] == 32
    del raw['18002']
    with pytest.raises(ValueError, match='missing start'):
        e.summarize(raw, LABELS)


def test_core_forbidden():
    model = torch.nn.Identity()
    with model.register_forward_pre_hook(e.no_core), pytest.raises(RuntimeError, match='forbidden'):
        model(torch.zeros(1))
