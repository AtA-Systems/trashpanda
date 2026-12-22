"""Read-only capacity audit. No learned forward passes or new evaluation draws."""
from collections import Counter
from itertools import combinations
import json
from math import comb
from pathlib import Path
import sys

import tokenizers
import torch

from . import ms5c3_data as c3, s18_bank
from .ms5c1_plan import b2, pin, reserve
from .ms5c1_prepare import PLAN, PLAN_SHA
from .ms5c2_report import load, write
from .ms5c3_report import model
from .ms5c_preflight import language_system, passes
from .run_ms5a import MANIFEST, checked
from .s18_frames import NAMES
from .s18b_prepare import LANGS, digest, encode_text
from .s18b_schema import BOUND, SEEDS, Codec

REPORTS = Path('reports/cognition')
PINS = {'ms5c3': '332603d406b423cffd735934b16c831f153e047ee85e5171d2f7f449eef02654',
        'ms5c3-probe': '20770d5a9c239cb9f0dd31826f4947814039dee48a1de7a622b6551df43d83ac',
        'ms5c-preflight': '6b23ec9d4a6666d2cbc417b64a80c836377eb2b5f7f862f540de289989b44b7e'}


def report(name):
    return json.loads(checked(REPORTS/(name+'.json'), PINS[name]))


def check(flag, reason):
    if not flag:
        raise ValueError(reason)


def capacity(groups, size):
    total = comb(len(NAMES), size)
    blocked = sum(g.startswith('people:') and g.count('|')==size-1 for g in groups)
    return dict(possible=total, excluded=blocked, remaining=total-blocked)


def slots(labels):
    codec = Codec(len(labels))
    ids = torch.tensor([labels.index(n) for n in NAMES])
    grid = torch.zeros(len(ids), 8, 8, dtype=torch.long)
    grid[:, -1, 0] = labels.index('older')
    grid[:, -1, 1] = ids
    grid[:, -1, 4] = ids.roll(1)
    codes = torch.zeros(len(ids), 5, dtype=torch.long)
    codes[:,0], codes[:,1] = ids, 1
    check(torch.equal(codec.unpack_events(codec.events(grid)),grid), 'name field round trip')
    check(torch.equal(codec.unpack_answers(codec.answers(codes)),codes), 'name code round trip')
    # Spare vector coordinates are not additional classes in the frozen table.
    grid[:, -1, 1] = len(labels)
    codes[:,0] = len(labels)
    check(not codec.unpack_events(codec.events(grid))[:,-1,1].any(), 'unknown event ID')
    check(not codec.answers(codes).valid.any(), 'unknown answer ID')
    return dict(concepts=len(labels), width=BOUND, names=len(ids), spare_coordinates=BOUND-len(labels),
                first_out_of_range=len(labels), event_field_erased=True, answer_rejected=True)


def interface(folder, weights, study, fit):
    m = json.loads(checked(folder/'manifest.json', MANIFEST))
    tok = tokenizers.Tokenizer.from_str(checked(folder/'tokenizer.json',m['tokenizer']).decode())
    labels = m['labels']
    check(passes(report('ms5c-preflight')['starts']), 'prior meaning checks')
    result = slots(labels)
    result.update(vocab=tok.get_vocab_size(),tokenizer=m['tokenizer'],manifest=MANIFEST)
    examples = {}
    for n in ('Alice','Bob','Carol','Lucía','Ximena','Avery'):
        check(n not in labels, 'unexpected name')
        examples[n] = dict(input_tokens=len(encode_text(tok,n))-2, answer_tokens=len(encode_text(tok,n,output=True))-2)
    result['examples_without_id'] = examples
    result['weights'] = {}
    for s in SEEDS:
        system = language_system(folder,weights,s,m)
        name = f'equality-{s}'
        step = fit['locked'][name]['selected']
        row, = (r for r in fit['fit']['traces'][name] if r['step']==step)
        core = model(study,name).parts['core']
        load(study,core,name,row)
        check(core.output.out_features==len(labels) and system.codec.table.shape==(len(labels),BOUND), 'core')
        for lang in LANGS:
            enc,dec = system.parts['enc_'+lang],system.parts['dec_'+lang]
            check(enc.token.num_embeddings==dec.output.out_features==tok.get_vocab_size(), 'text vocabulary')
            check(enc.output.out_features==len(labels) and dec.unit[0].in_features==BOUND, 'concept width')
        result['weights'][name] = dict(step=step,sha256=row['sha256'])
    return result


def practice(study, fit):
    from io import BytesIO
    m = json.loads(checked(study/'train/manifest.json', MANIFEST))
    labels = m['labels']
    raw = checked(study/'train/pack.pt',fit['inventory']['panels']['pack'])
    train = torch.load(BytesIO(raw),weights_only=True,map_location='cpu')['train']
    fields = train['fields'].reshape(-1,8,8)
    codes = train['codes'].reshape(-1,5)
    mask = torch.isin(fields[:,-1,0], torch.tensor([labels.index(q) for q in b2.data._INVERSE]))
    names = set(NAMES)
    def values(x):
        return {labels[i] for i in x.unique().tolist()} & names
    for x in (fields[mask,:7,1],fields[mask,:7,4],fields[mask,7,1],fields[mask,7,4],codes[mask,0]):
        check(values(x)==names,'incomplete name support')
    queries = {frozenset((labels[q[1]],labels[q[4]])) for q in fields[mask,-1].tolist()}
    familiar = {frozenset(p) for grid in fields[~mask].flatten(1).tolist()
                for p in combinations(names.intersection(labels[t] for t in grid),2)}
    check(queries==familiar==b2._ALLOWED, 'exposure mismatch')
    return dict(comparisons=int(mask.sum()), query_pairs=len(queries), familiar_cooccurrences=len(familiar),
                identical_pair_sets=True, names_in_each_endpoint_and_answers=len(names))


def ledger(fit):
    plan = json.loads(checked(PLAN,PLAN_SHA))
    first,swap,excluded = reserve()
    check(pin(swap)==plan['downstream'] and pin(sorted(excluded))==plan['exclusions'], 'reservation drift')
    protected = {g for split in swap.values() for groups in split.values() for g in groups}
    check(len(protected)==640,'protected groups')
    probe = report('ms5c3-probe')
    check(probe['panel']==fit['inventory']['probe'],'probe drift')
    extra = set(probe['groups'])
    # Replay identities only. Never forward prompts through a learned component.
    used,_ = c3.history()
    check(protected<=used and used.isdisjoint(extra),'overlapping prior groups')
    used.update(extra)
    latest = c3.panels(extra)
    check(list(map(pin,latest))==[fit['inventory']['panels'][k] for k in ('validation','confirmation')], 'panel drift')
    for split in latest:
        used.update(r['group'] for rows in split.values() for r in rows)
    singles = {b2._group(p) for p in combinations(NAMES,2)}
    remain = singles-used
    allowed = {b2._group(p) for p in b2._ALLOWED}
    bank = {b2._group(args[:2]):family for _,family,_,_,_,args in s18_bank.worlds() if family!='polarity'}
    check(set(bank)==singles-allowed, 'bank partition')
    # A lower bound on subquery reuse, independent of earlier MS5A/B studies.
    subqueries = set()
    for split in (*first,*c3.previous.panels(),*latest):
        for f, rows in split.items():
            if f not in c3.REGRESSION:
                subqueries.update(b2._group((r['query'][1],r['query'][4])) for r in rows if r['group'].count('|')>1)
    counts = {str(n):capacity(used,n) for n in range(2,6)}
    check(len(remain)==counts['2']['remaining'],'invalid pair key')
    return dict(groups=counts, protected=len(protected), bank_pairs=len(bank), remaining_training_safe=len(remain&allowed),
                remaining_in_18a=dict(Counter(bank[g] for g in remain if g in bank)),
                remaining_queried_in_larger_c_panels=len(remain&subqueries),
                shortfall_one_panel=max(0,32-len(remain)), shortfall_two_panels=max(0,64-len(remain)))


def main(folder,weights,study,dest):
    torch.set_num_threads(1)
    fit = report('ms5c3')
    result = dict(sources=PINS, interface=interface(folder,weights,study,fit), practice=practice(study,fit),
                  history=ledger(fit))
    if dest.exists():
        check(json.loads(dest.read_bytes())==result,'inventory mismatch')
    else:
        write(dest,result)
    print(json.dumps(result['history'],sort_keys=True))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
