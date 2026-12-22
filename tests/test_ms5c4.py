"""No real panels or trained weights. Exercise both wire paths and the Option A gates."""
from copy import deepcopy

import pytest
import torch

from scripts import ms5c4_eval as ev, ms5c4_report as r
from scripts.s18b_system import System
from scripts.s18b_prepare import encode_rows, fit_text


def fake(n):
    labels = ['', '<end>', '+', 'older', 'Ada', 'Bia', 'not specified', 'conflicting information']
    fact = ('older','Ada','','','Bia','','+','')
    query = ('older','Ada','','','Bia','','','')
    rows = [dict(facts=(fact,),query=query,answer=('Ada',),text=dict(en='Ada',es='Ada'),
                 passage=dict(en='ada bia',es='ada bia'),question=dict(en='ada',es='ada')) for _ in range(n)]
    tok = fit_text(['ada bia','Ada']*3)
    manifest = dict(labels=labels,vocab=tok.get_vocab_size())
    system = System('categorical',18001,manifest,None).eval()
    core = System('equality',18001,manifest,None).parts['core'].eval()
    return system,core,tok,rows,encode_rows(rows,labels,tok)


@torch.inference_mode()
def test_cpu_dry_run_and_restore():
    system,core,tok,rows,batch = fake(44)
    original = system.parts['core']
    details, errors, _ = ev.collect(system,core,tok,{'singles':rows},{'singles':batch})
    assert system.parts['core'] is original and set(errors['singles'])=={'en','es'}
    obs = r.observations(details['singles'],rows,system.labels)
    counts = r.reduce_family('singles',obs,[])
    assert counts['selected']['n']==22 and counts['blank']['counts']['gold']==0
    assert obs['blank']['errors']['es_en']['rejected']==44
    details['singles']['query_only']['en'][0]['grid'][0][0] = 3
    with pytest.raises(ValueError,match='partner drift'):
        r.observations(details['singles'],rows,system.labels)


@torch.inference_mode()
@pytest.mark.parametrize('what',['replay','weight'])
def test_restoration_guard(monkeypatch,what):
    system,core,tok,rows,batch = fake(2)
    original = system.parts['core']
    old = ev.ev._family
    def changed(model,tok,batch,route):
        output,tokens = old(model,tok,batch,route)
        if route=='blank':
            if what=='weight':
                model.parts['enc_es'].register_buffer('unexpected', torch.ones(1))
            else:
                original.register_forward_hook(lambda mod,args,y: torch.zeros_like(y).index_fill(-1,torch.tensor([4]),1.))
        if what=='replay' and route=='original' and original._forward_hooks:
            tokens['en']['en'][0][0] = -10
        return output,tokens
    monkeypatch.setattr(ev.ev,'_family',changed)
    with pytest.raises(ValueError,match='weight drift|reinstalled original'):
        ev.collect(system,core,tok,{'test':rows},{'test':batch})
    assert system.parts['core'] is original


def perfect():
    obs = {}
    for f in ev.BLOCKS:
        obs[f] = {}
        n = 44 if f=='singles' else 128
        for route in ev.ROUTES:
            success = route in ('original','selected')
            masks = {k:('1' if success or (k in r.old.FIELDS and route=='blank') else '0')*n for k in r.old.ALL}
            err = dict.fromkeys(r.old.ERRORS,0)
            if route=='blank':
                err['rejected']=n
            obs[f][route]=dict(masks=masks,errors={k:err.copy() for k in r.old.OUTPUTS})
    return obs


def test_full_reduction_and_gate_boundaries():
    obs = perfect()
    scope = ['equal']*32+['unequal']*32
    summary = r.summarize(obs,scope)
    assert summary['passed'] and all(summary['controls'].values())
    for f,misses,passed in [('singles',1,False),('direct',1,True),('direct',2,False),
                            ('edge',12,True),('edge',13,False),('scope',6,True),('scope',7,False),
                            ('day',6,True),('day',7,False)]:
        trial=deepcopy(obs)
        masks=trial[f]['selected']['masks']
        offset=2 if f in r.PAIRED else 1
        for k in ('es_en','es_both'):
            masks[k]='0'*(misses*offset)+masks[k][misses*offset:]
        assert r.summarize(trial,scope)['passed'] is passed
    obs['singles']['query_only']['masks']['gold']='1'*44
    assert not r.summarize(obs,scope)['passed']


def test_bad_pin():
    with pytest.raises(ValueError, match='wrong panel'):
        ev.restore_panel(dict.fromkeys(ev.BLOCKS,[]))


def test_saved_pipeline(tmp_path,monkeypatch):
    # Real forward paths on random initialization, with fake prompts only.
    system,core,tok,rows,batch = fake(128)
    panel = {f:deepcopy(rows[:44 if f=='singles' else 128]) for f in ev.BLOCKS}
    # Force EOS to exercise the decoder without 32 random autoregressive steps.
    with torch.no_grad():
        for lang in ev.LANGS:
            system.parts['dec_'+lang].output.bias[ev.EOS] = 100.
    for row in panel['scope'][:64]:
        row['facts'] = row['facts']*4
    for row in panel['scope'][64:]:
        row['facts'] = row['facts']*3
    panel_file = tmp_path/'fake.json'
    ev.write(panel_file,panel)
    manifest = tmp_path/'manifest.json'
    ev.write(manifest,dict(labels=system.labels))
    for module in (ev,r):
        monkeypatch.setattr(module,'PANEL',ev.pin(panel))
        monkeypatch.setattr(module,'selected',lambda: {'dummy':'weights'})
        monkeypatch.setattr(module,'SEEDS',(18001,))
    monkeypatch.setattr(r,'MANIFEST',ev.digest(manifest.read_bytes()))
    def prep(*args):
        parsed=ev.restore_panel(r.read(panel_file))
        batches={k:encode_rows(v,system.labels,tok) for k,v in parsed.items()}
        return parsed,batches,tok,{18001:(system,core)}
    monkeypatch.setattr(ev,'prepare',prep)
    out=tmp_path/'out'
    args=(tmp_path,tmp_path,tmp_path,panel_file,out)
    ev.run('preflight',*args)
    assert not out.exists()
    ev.run('score',*args)
    with pytest.raises(FileExistsError):
        ev.run('score',*args)
    dest=tmp_path/'result.json'
    assert not r.build(tmp_path,panel_file,out,dest)
    published=r.read(dest)
    assert not r.verify(published)
    published['passed']=True
    with pytest.raises(ValueError,match='qualification decision'):
        r.verify(published)
    (out/'18001.json').write_text('{}')
    with pytest.raises(ValueError,match='wrong input'):
        r.build(tmp_path,panel_file,out,dest)
