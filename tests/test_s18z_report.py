import gzip
import json
from itertools import product

import pytest
import torch
from tokenizers import Tokenizer, models

from scripts import s18z_report as r
from scripts.s18x_eval import evaluate

pytestmark = pytest.mark.acceptance


def _tokenizer():
    return Tokenizer(models.WordLevel({str(i):i for i in range(768)}))


def test_cpu_readout_matches_reference_on_dummy_inputs():
    tokenizer = _tokenizer()
    manifest = dict(labels=list(map(str, range(118))), vocab=768)
    system = r.System('categorical', 18001, manifest, None).eval()
    reader = r.Reader(*r.SHAPES['S'], 18001).eval()
    batch = {}
    for side in ('p', 'q'):
        tokens = torch.tensor([[1,5,2,0], [1,6,2,0]] * 2)
        batch[side+'_tokens'] = tokens
        batch[side+'_fields'] = r._encode(reader, tokens, side == 'q').clone()
        batch[side+'_links'] = torch.zeros_like(batch[side+'_fields'])
        batch[side+'_starts'] = torch.zeros_like(tokens)
        batch[side+'_unit_ids'] = torch.zeros(4,4,8, dtype=torch.long)
    # Ignore order but not a changed fact or query. Repeated inputs must scatter
    # back to the right position even when the references differ.
    batch['p_fields'][0] = batch['p_fields'][0].flip(0)
    batch['p_fields'][2,0,0] = 2 + (int(batch['p_fields'][2,0,0]) % 115)
    batch['q_fields'][3,0,0] = 2 + (int(batch['q_fields'][3,0,0]) % 115)
    batch['codes'] = torch.tensor([[5,1,0,0,0], [6,1,0,0,0]] * 2)
    actual = r.measure(reader, system, dict(keys=[0,1], data=batch), tokenizer)
    expected = evaluate(reader, system, batch, 'en')
    for k in ('passage','query','joint','core','gold_facts','gold_query','gold_core'):
        assert actual['members'][k] == expected[k].tolist()
        assert actual['pairs'][k] == expected[k].view(-1,2).all(1).tolist()
    assert actual['pairs']['passage'] == [True,False]
    for dst in r.LANGS:
        assert actual['texts'][dst] == [r.decode_text(tokenizer, t) for t in expected[dst].tolist()]


def test_interventions_and_invalid_decode(monkeypatch):
    manifest = dict(labels=list(map(str, range(118))), vocab=768)
    system = r.System('categorical', 18001, manifest, None).eval()
    # The dummy core needs both predicate IDs to be 5 to produce a correct answer.
    def core(wire):
        ids = system.codec.unpack_events(wire)
        ok = ids[:,[0,7],0].eq(5).all(1)
        codes = torch.zeros(len(ids),5,dtype=torch.long)
        codes[ok,0], codes[ok,1] = 5,1
        return torch.nn.functional.one_hot(codes,118).float()
    monkeypatch.setattr(system.parts['core'], 'forward', core)
    gp = torch.full((4,7,8),5)
    gq = torch.full((4,1,8),5)
    p,q = gp.clone(),gq.clone()
    p[[1,3],0,0] = 6
    q[[2,3],0,0] = 6
    codes = torch.tensor([[5,1,0,0,0]]*4)
    members, predicted = r._routes(system,p,q,gp,gq,codes)
    assert members['core'].tolist() == [True,False,False,False]
    assert members['gold_facts'].tolist() == [True,True,False,False]
    assert members['gold_query'].tolist() == [True,False,True,False]
    assert members['gold_core'].all()
    for dst, token in [('en',5),('es',6)]:
        def decode(wire,bos,eos,t=token):
            return torch.tensor([[t,eos]]*len(wire.valid))
        monkeypatch.setattr(system.parts['dec_'+dst], 'decode', decode)
    texts = r._decode(system,_tokenizer(),predicted,['5']*4,members)
    assert texts == {'en':['5',None,None,None], 'es':['6',None,None,None]}
    assert not members['both'].any()


def _panel(lang, name):
    keys = list(product(r.TASKS[lang], range(64), *r.GRIDS[name]))[::-1]
    return dict(keys=keys, coverage=[i < 32 for _,i,_,_ in keys], data={})


def test_panel_alignment_and_coverage():
    panel = _panel('es', 'main')
    ix = r._indices(panel, 'es', 'main')['main-UH-bag']
    assert panel['keys'][ix[4,13]] == ('cook',13,'UH','bag')
    panel['coverage'][0] = 1
    with pytest.raises(ValueError, match='coverage'):
        r._indices(panel, 'es', 'main')
    panel['keys'][0] = panel['keys'][1]
    with pytest.raises(ValueError, match='duplicate'):
        r._indices(panel, 'es', 'main')


def test_single_readout_with_aliases_and_partner_checks(tmp_path, monkeypatch):
    # Full key matrix, synthetic scores, no released data or trained parameters.
    for lang in r.LANGS:
        for name,suffix in [('main',''), ('diag','-diag')]:
            torch.save(_panel(lang, name), tmp_path/f'{lang}-locked{suffix}.pt')
    def model(*args):
        return torch.nn.Linear(1,1,bias=False)
    monkeypatch.setattr(r,'Reader', model)
    monkeypatch.setattr(r,'System', model)
    original = {s:model().state_dict() for s in r.SEEDS}
    partner_hashes = {}
    for seed,state in original.items():
        system = model()
        system.load_state_dict(state)
        partner_hashes[str(seed)] = r.pins(system)
    checkpoints = {f'{s}-{l}-{a}':{snap:{'weight':torch.zeros(1,1)} for snap in r.SNAPSHOTS}
                   for s,l,a in product(r.SEEDS, r.LANGS, r.ARMS)}
    for s,l in product(r.SEEDS, r.LANGS):
        checkpoints[f'{s}-{l}-W']['selected']['weight'].fill_(1)
    calls = []
    def measure(reader, system, panel, tok):
        calls.append(len(panel['keys']))
        assert not reader.training and not system.training
        win = bool(reader.weight.item())
        passage = [win and p == 'UH' and k == 'bag' and i < 32 for _,i,p,k in panel['keys']]
        return dict(keys=panel['keys'], pairs={'passage':passage},
                    members={'passage':[x for v in passage for x in (True,v)]})
    monkeypatch.setattr(r, 'measure', measure)
    dest = tmp_path/'out'
    pack = dict(tokenizer=_tokenizer().to_str(), manifest={}, vectors=None)
    args = (tmp_path, dest, pack, original, checkpoints)
    with pytest.raises(ValueError, match='partner'):
        r.read_locked(*args, {**partner_hashes, '18003':{}})
    assert not calls
    result = r.read_locked(*args, partner_hashes)
    assert result == json.loads((dest/'summary.json').read_bytes())
    assert calls == [3840,2560]*24 and len(result['hashes']) == 24
    fit = '18001-en-W'
    sha = result['aliases'][fit]['selected']
    assert sha != result['aliases'][fit]['stop']
    path = dest/f'{fit}-{sha}.json.gz'
    assert result['hashes'][path.name] == r.digest(path.read_bytes())
    assert len(json.loads(gzip.decompress(path.read_bytes()))['main']['coverage']) == 3840
    assert result['primary']['contrasts']['W-S']['UH']['mean'] == .5
    assert result['primary']['contrasts']['W-S']['FS']['mean'] == 0
    cell = result['cells']['W']['selected']
    assert cell['main-UH-bag']['single_passage']['mean'] == .75
    assert cell['main-UH-bag-known']['mean']['passage'] == 1
    assert cell['main-UH-bag-uncovered']['mean']['passage'] == 0
    assert cell['main-UH-broad-negative_only']['pair_observations'] == 22*6
    assert cell['diag-BH-bag']['passage']['mean'] == 0
    with pytest.raises(FileExistsError):
        r.read_locked(*args, partner_hashes)
    assert len(calls) == 48
    del checkpoints[fit]['selected']
    with pytest.raises(ValueError, match='matrix'):
        r._inventory(checkpoints)
