"""Reduce retained handoff logs without executing models or reopening panels."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

import tokenizers
import torch

from . import ms5eb1 as run, ms5e1_report as prior
from .lookup_audit import check_transport
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .ms5d_data import require
from .s18b_prepare import digest, LANGS


def policy(trace,row,labels):
    target=labels.index(row['target'])
    expected=[[labels.index(k) for k in row['key']]] if row['call'] else []
    last=trace['actions'][-1] if trace['actions'] else {}
    ids=last.get('ids',[])
    return dict(dispatch=trace['dispatches']==expected and trace['lookups']==len(expected),
                meaning=ids[:2]==[target,1] and trace['answer'] is not None,
                accepted=trace['error'] is None)


def signature(trace,labels):
    def convert(item):
        if item['kind']=='finish':
            return item
        return {k:labels[v] if k in ('object','color','room') else v for k,v in item.items()}
    return ([convert(a) for a in trace['actions']], [convert(a) for a in trace['responses']],
            trace['core_calls'],trace['lookups'],trace['error'],trace['answer'],trace['outputs'])


def counts(records):
    return dict(total=len(records),**{key:sum(int(r[key]) for r in records) for key in records[0]})


def cell(traces,rows,labels,codec,tok,arm,other,other_labels):
    totals=[]
    failed=[]
    versions=defaultdict(list)
    families=defaultdict(list)
    groups=defaultdict(list)
    for i,(t,r) in enumerate(zip(traces,rows,strict=True)):
        if arm=='anonymous':
            check_transport(t,run.anon.DOMAIN)
        text=prior.transition(t,r,labels,codec,tok)
        ordered=t['grid']==run.grid(r,labels)
        fields=prior.field_match(t,r,labels)
        same=other is None or signature(t,labels)==signature(other[i],other_labels)
        if arm in LANGS:
            require(t['tokens']==run.ep.inputs(tok,*run.fx.text(r,arm)),'input drift')
        else:
            require(ordered,'supplied wire drift')
        p=policy(t,r,labels)
        decoded=text==dict(en=r['target'],es=run.b.data._ES[r['target']])
        task=all(p.values()) and decoded
        parity=same or (arm in LANGS and not ordered)
        joint=fields and task and parity
        entry=dict(**p,fields=fields,ordered=ordered,decoded=decoded,en=text['en']==r['target'],
                   es=text['es']==run.b.data._ES[r['target']],same=same,parity=parity,joint=joint,
                   masked=not fields and task,policy_on_exact=fields and not all(p.values()),
                   output_only=fields and all(p.values()) and not decoded,calls=t['core_calls'],lookups=t['lookups'])
        totals.append(entry)
        versions[r['version']].append(joint)
        groups[r['tag']].append(joint)
        families[r['tag'].split('/')[0]].append(joint)
        if not joint:
            failed.append(dict(index=i,tag=r['tag'],version=r['version'],error=t['error'],metrics=entry))
    def summary(table):
        return {key:[sum(items),len(items)] for key,items in table.items()}
    return dict(counts=counts(totals),versions=summary(versions),families=summary(families),
                complete=sum(all(x) for x in groups.values()),initials=len(groups),failures=failed),totals


def replay(path,local=None):
    raw=path.read_bytes()
    data=json.loads(gzip.decompress(raw))
    p=data['plan']
    rows=run.panel()
    require(p['sources']==run.sources() and pin(rows)==pin(p['rows']) and p['steps']==run.STEPS and
            p['selection']==run.selection.SHA and p['threads']==2 and p['seconds']==run.LIMIT,'plan drift')
    before=list(run.fx.legacy_indices(rows))
    require(before==p['reader_rows'] and len(rows)==594 and len(before)==144,'reader panel')
    tok=tokenizers.Tokenizer.from_str(p['tokenizer'])
    labels=p['labels']
    require(run.vocabulary(labels)==p['alias'],'label map')
    require(p['tokens']=={l:[run.ep.inputs(tok,*run.fx.text(r,l)) for r in rows] for l in LANGS},'token plan')
    if local:
        require(pin(p)==pin(read(local/'freeze.json'))==read(local/'started.json')['plan'],'start mismatch')
        receipt=read(local/'done.json')
        require(receipt['archive']==digest(raw) and receipt['seconds']<=run.LIMIT,'time or archive')
    chosen=run.selection.original()['selection']['starts']
    results={}
    codec=prior.Codec(len(labels))
    for k in run.STEPS:
        item=data['logs'][k]
        require(p['weights'][k]['tool']==chosen[k]['selected']['weights'] and
                all(p['weights'][k][n]==p['states'][k][n] for n in ('reader','partners')),'identity')
        for arm,block in item.items():
            require(block['state']==p['weights'][k] and block['elapsed']<=run.LIMIT,'block drift')
            if local:
                require(block==read(local/f'{k}-{arm}.json'),'block log drift')
        a,b,c=[item[n]['traces'] for n in ('anonymous','real','live')]
        reader=item['before']['traces']
        restored=reader==item['after']['traces']
        parts={}
        parts['anonymous'],_=cell(a,rows,p['alias'],codec,tok,'anonymous',None,None)
        parts['real'],_=cell(b,rows,labels,codec,tok,'real',a,p['alias'])
        for l in LANGS:
            live=[x[l] for x in c]
            metrics,flags=cell(live,rows,labels,codec,tok,l,b,labels)
            contrasts=defaultdict(set)
            for r,f in zip(rows,flags,strict=True):
                if r['facts'] and f['joint'] and r['version'] in ('hit','changed'):
                    contrasts[r['tag']].add(r['target'])
            log=[]
            for j,i in enumerate(before):
                r=rows[i]
                t=reader[j][l]
                require(t['tokens']==live[i]['tokens'] and t['grid']==live[i]['grid'] and
                        t['event']==live[i]['event'] and t['lookups']==0,'reader input or charge')
                text=prior.transition(t,r,labels,codec,tok)
                correct=policy(t,dict(r,target=r['local'],call=False),labels)
                local_text=text==dict(en=r['local'],es=run.b.data._ES[r['local']])
                log.append(dict(local=all(correct.values()) and local_text,invalid=t['error'] is not None,
                                fields=prior.field_match(t,r,labels),contrast=len(contrasts[r['tag']])==2))
            metrics['reader']=counts(log)
            parts[l]=metrics
        passed=restored and all(m['counts']['joint']==len(rows) for m in parts.values()) and all(
            parts[l]['reader']['contrast']>0 for l in LANGS)
        results[k]=dict(passed=passed,restored=restored,arms=parts)
    require(set(data['logs'])==set(run.STEPS),'starts')
    return dict(plan=pin(p),archive=digest(raw),elapsed=max(v['after']['elapsed'] for v in data['logs'].values()),
                passed=all(x['passed'] for x in results.values()),starts=results)


if __name__=='__main__':
    torch.set_num_threads(1)
    blob,out,*local=map(Path,sys.argv[1:])
    report=replay(blob,*local)
    if out.exists():
        require(report==read(out),'replay drift')
    else:
        write(out,report)
    print('Strict handoff:',report['passed'],pin(report))
