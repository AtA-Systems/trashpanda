from collections import Counter
import gzip
import json
from types import SimpleNamespace

import pytest
import torch
import tokenizers

from scripts import ms5eb1 as b, ms5eb1_report as report


def test_fixture_coverage_and_overlap():
    rows=b.panel()
    assert b.overlap(rows)==3
    assert len(rows)==594 and len(list(b.fx.legacy_indices(rows)))==144
    assert Counter(r['tag'].split('/')[0] for r in rows)==dict(same_object=232,same_color=232,absent=120,bare=10)
    assert sum(r['call'] for r in rows)==466
    assert len(set(r['tag'] for r in rows))==146
    for v in ('hit','changed','miss'):
        assert sum(r['version']==v for r in rows)==82
    assert sum(r['version']=='excluded' for r in rows)==56
    for r in rows:
        if r['fault']:
            assert sum(a!=c for a,c in zip(r['reply'][:2],r['key']))==1
            assert r['target']==b.b.MISSING


def test_real_and_anonymous_oracle(monkeypatch):
    old=json.loads(gzip.decompress(b.anon.ARCHIVE.read_bytes()))['plan']
    tok=tokenizers.Tokenizer.from_str(old['codec_text'])
    labels=old['labels']
    alias=b.vocabulary(labels)
    assert [alias.index(x) for x in b.b.OBJECTS]==[4,5,6,7]
    assert not set(labels.index(x) for x in b.b.OBJECTS) & {4,5,6,7}
    with pytest.raises(ValueError):
        b.vocabulary(labels[::-1])
    from scripts.s18b_prepare import encode_text
    def decode(s,wire):
        meaning=labels[int(wire.values[0,0,:128].argmax())]
        return {lang:encode_text(tok,x,output=True)[1:] for lang,x in [('en',meaning),('es',b.b.data._ES[meaning])]}
    monkeypatch.setattr(b.ep,'terminal',decode)
    system=SimpleNamespace(codec=b.anon.CODEC)
    cache={}
    rows=b.panel()
    def traces(names,domain):
        ref=b.fx.Reference(system.codec,names)
        return [b.supplied(system,tok,ref,r,names,domain,cache) for r in rows]
    a=traces(alias,b.anon.DOMAIN)
    real=traces(labels,b.ep.domain(labels))
    for values,names,arm,other in [(a,alias,'anonymous',None),(real,labels,'real',a)]:
        metrics,_=report.cell(values,rows,names,system.codec,tok,arm,other,alias)
        assert metrics['counts']['joint']==594 and metrics['complete']==146
    real[0]['steps'][0]['event']={}
    with pytest.raises(ValueError):
        report.cell(real,rows,labels,system.codec,tok,'real',a,alias)


def test_suffix_and_charge():
    row=b.panel()[0]
    names=['','end',row['target']]
    t=dict(actions=[dict(ids=[2,1,2,0,0])],answer='exists',dispatches=[],lookups=0,error=None)
    assert all(report.policy(t,row,names).values())
    t['lookups']=1
    assert not report.policy(t,row,names)['dispatch']
    t['actions'][0]['ids']=[2,2,1,0,0]
    assert not report.policy(t,row,names)['meaning']
