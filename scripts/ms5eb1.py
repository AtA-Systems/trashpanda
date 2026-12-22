"""One-shot bilingual handoff, COG-EXP-019EB1. No fitting or holdout access."""
from dataclasses import replace
import gzip
import io
import json
from pathlib import Path
import platform
import sys
import time
import zipfile

import tokenizers
import torch

from trashpanda.cognition.lookup import Legacy, execute, answer_payload
from trashpanda.cognition.tool_core import ToolCore
from . import ms5e1 as legacy, ms5e1_endpoint as ep, ms5e1_fixtures as fx
from . import ms5e2_language as lang, ms5e2_context as context, ms5ew_sandbox as anon
from . import ms5ew3_confirm as selection
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .ms5d_data import require
from .run_ms5a import fingerprint
from .s18b_data import resolve
from .s18b_prepare import LANGS, decode_text, digest

world=lang.fx
b=world.b
LIMIT=1800
STEPS=selection.STEPS
EXTRA=['scripts/ms5eb1.py','scripts/ms5eb1_report.py','tests/test_ms5eb1.py',
       'docs/experiments/COG-EXP-019EB1-protocol.md','scripts/ms5e2_context.py',
       'scripts/ms5e2_language.py','scripts/ms5d_eval.py']


def sources():
    old=selection.original()['plan']['sources']
    paths=set(old)|set(legacy.sources())|set(EXTRA)|set(selection.EXTRA)
    result={p:digest(Path(p).read_bytes()) for p in sorted(paths)}
    require(all(result[k]==v for k,v in old.items()),'W3 drift')
    return result


def rename(key):
    return ({'calculator':'blanket','blanket':'calculator'}.get(key[0],key[0]),key[1])


def variants(c,i):
    if not c.call:
        room=next(r for r in c.rooms if r!=c.local)
        yield 'empty',None,c.local,False
        yield 'misleading',(*c.key,room),c.local,False
        return
    yield 'miss',None,b.MISSING,False
    for j,room in enumerate(c.rooms[2:]):
        yield ('hit','changed')[j],(*c.key,room),room,False
    if c.excluded:
        yield 'excluded',(*c.key,c.excluded[0]),b.CONFLICT,False
    for field in ('object','color'):
        options=[(kind,k) for kind,k in c.foils if kind.endswith(field)]
        kind,key=options[-1 if i%2 else 0]
        yield kind,(*key,c.rooms[2]),b.MISSING,True


def panel():
    rows=[]
    for g in world.groups(retired=True):
        used={rename(k) for k in (*g.keys,*g.faults,*(k for pair in g.faults.values() for k in pair))}
        for i,layout in enumerate(('1-000','3-111')):
            rooms=lang.legal(used,i+2,int(layout[0]))
            if i:
                rooms=(rooms[1],rooms[0],*rooms[2:])
            for c in world.cases(g,True):
                if c.facts and c.name.split('/')[2]!=layout:
                    continue
                lut=dict(zip(c.rooms,rooms,strict=True))
                facts=tuple(b.fact(rename(f[2:4]),lut[f[5]],f[6]) for f in c.facts)
                c=replace(c,key=rename(c.key),facts=facts,rooms=rooms,local=lut.get(c.local,c.local),
                          excluded=tuple(lut[r] for r in c.excluded),foils=tuple((kind,rename(k)) for kind,k in c.foils))
                require(resolve(facts,b.parent.query(c.key))==(c.local,),'local oracle')
                tag=c.name.replace('/bare/bare/',f'/{layout}/bare/')
                j=list(world.TABLE).index(c.row) if facts else 0
                for kind,reply,target,fault in variants(c,i+j):
                    require(c.key in b.KEYS and (not reply or reply[:2] in b.KEYS),'key escape')
                    rows.append(dict(tag=tag,version=kind,facts=facts,key=c.key,local=c.local,
                                     call=c.call,reply=reply,target=target,fault=fault))
    return rows


def overlap(rows):
    old,_=lang.panel()
    def triple(facts):
        return frozenset(x[2:4] for x in facts)
    prior={triple(f) for _,f in old+context.panel(old)[0]}
    prior.update(triple(r['facts']) for r in fx.cases())
    current={triple(r['facts']) for r in rows if r['facts']}
    require(len(current)==3 and not prior.intersection(current),'spent triple')
    return len(current)


def vocabulary(labels):
    names=list(labels)
    for i,x in enumerate(('Adela','Alba','Belén','Blanca')):
        names[names.index(x)]=f'o{i}'
    for prefix,bank in [('c',('black','blue','gray','green','purple','red','white','yellow')),('r',b.ROOMS)]:
        for i,x in enumerate(bank):
            names[names.index(x)]=prefix+str(i)
    require(tuple(names)==anon.LABELS,'vocabulary drift')
    # Only A uses this coordinate map. Keep every other production name intact.
    result=list(labels)
    for i,obj in enumerate(b.OBJECTS):
        j=anon.INDEX['o'+str(i)]
        result[j],result[labels.index(obj)]=obj,labels[j]
    return result


def grid(row,labels):
    words=(*row['facts'],*(('',)*8 for _ in range(7-len(row['facts']))),b.parent.query(row['key']))
    return [[labels.index(x) for x in f] for f in words]


def load_tool(root,k):
    row=selection.original()['rows'][STEPS[k]//5000]
    path=root/'raw'/f'{STEPS[k]:06d}.zip'
    require(selection.w.file_sha(path)==row['archive'],'checkpoint archive')
    with zipfile.ZipFile(path) as z:
        raw=z.read('checkpoint.pt')
    require(digest(raw)==row['checkpoint'],'checkpoint digest')
    core=ToolCore().eval().requires_grad_(False)
    core.load_state_dict(torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu')['models'][k])
    return core


def identities(system,reader,tool):
    return dict(reader=pin(fingerprint(reader)),partners=lang.prior._partners(system),
                tool=selection.w.gpu.fingerprint(tool))


def prepare(folder,weights,c3,root):
    rows=panel()
    manifest,tok,systems,states=lang.prior.readers(folder,weights,c3)
    labels=manifest['labels']
    alias=vocabulary(labels)
    require(len(rows)==594 and len(list(fx.legacy_indices(rows)))==144,'fixture dimensions')
    targets={r['target'] for r in rows}
    require(targets<=set(lang.MEANINGS) and not {labels.index(x) for x in targets} &
            (ep.domain(labels).objects|anon.DOMAIN.objects),'object target')
    tools={k:load_tool(root,k) for k in STEPS}
    ids={k:identities(s,s.parts['core'],tools[k]) for k,s in systems.items()}
    chosen=selection.original()['selection']['starts']
    for k,s in systems.items():
        require(list(s.labels)==labels and torch.equal(s.codec.table,anon.CODEC.table),'codec mismatch')
        require(ids[k]['tool']==chosen[k]['selected']['weights'] and
                chosen[k]['selected']['step']==STEPS[k],'wrong tool')
    tokens={l:[ep.inputs(tok,*fx.text(r,l)) for r in rows] for l in LANGS}
    plan=dict(rows=rows,tokens=tokens,tokenizer=tok.to_str(),labels=labels,alias=alias,
              weights=ids,states=states,steps=STEPS,selection=selection.SHA,sources=sources(),
              triples=overlap(rows),reader_rows=list(fx.legacy_indices(rows)),seconds=LIMIT,
              threads=torch.get_num_threads(),python=platform.python_version(),torch=str(torch.__version__),
              tokenizers=tokenizers.__version__,machine=platform.machine())
    return plan,tok,systems,tools


def supplied(system,tok,step,row,labels,domain,cache):
    fields=grid(row,labels)
    events=system.codec.events(torch.tensor([fields]))
    source=fx.source(row,labels)
    trace=dict(grid=fields,event=ep.wire_hash(events),steps=[],dispatches=[],version=source.version,
               answer=None,outputs=None)
    def observed(wire,state):
        if isinstance(state,ep.Initial):
            value=dict(kind='initial')
        elif isinstance(state,ep.Hit):
            value=dict(kind='hit',object=state.object_id,color=state.color_id,room=state.room_id)
        else:
            value=dict(kind='miss')
        trace['steps'].append(dict(event=ep.wire_hash(wire),state=value))
        return step(wire,state)
    def dispatch(req):
        trace['dispatches'].append([req.object_id,req.color_id])
        return source(req)
    trace.update(execute(events,observed,dispatch,domain))
    if trace['actions'] and trace['error'] in (None,'invalid_answer'):
        ids=trace['actions'][-1].get('ids')
        if answer_payload(ids,len(labels)):
            answer=system.codec.answers(torch.tensor([ids]))
            trace['answer']=ep.wire_hash(answer)
            key=tuple(ids)
            if key not in cache:
                cache[key]=ep.terminal(system,answer)
            trace['outputs']=cache[key]
            if not trace['error'] and any(decode_text(tok,x) is None for x in cache[key].values()):
                trace['error']='invalid_text'
    return trace


@torch.inference_mode()
def collect(plan,tok,systems,tools,root,start):
    logs={}
    for k,s in systems.items():
        reader=s.parts['core']
        tool=tools[k]
        cache={}
        logs[k]={}
        try:
            for arm in ('before','anonymous','real','live','after'):
                if arm=='anonymous':
                    del s.parts['core']
                if arm=='after':
                    s.parts['core']=reader
                old=arm in ('before','after')
                indices=plan['reader_rows'] if old else range(len(plan['rows']))
                block=[]
                for i in indices:
                    if time.monotonic()-start>=LIMIT:
                        raise TimeoutError('CPU cap')
                    r=plan['rows'][i]
                    if arm in ('anonymous','real'):
                        labels=plan['alias'] if arm=='anonymous' else plan['labels']
                        domain=anon.DOMAIN if arm=='anonymous' else ep.domain(labels)
                        result=supplied(s,tok,tool.step,r,labels,domain,cache)
                    else:
                        step=Legacy(s.parts['core']) if old else tool.step
                        result={l:ep.run(s,tok,step,fx.source(r,s.labels),*fx.text(r,l)) for l in LANGS}
                    block.append(result)
                state=identities(s,reader,tool)
                require(state==plan['weights'][k],'weight drift')
                logs[k][arm]=dict(state=state,elapsed=time.monotonic()-start,traces=block)
                write(root/f'{k}-{arm}.json',logs[k][arm])
                print(k,arm,len(block),round(time.monotonic()-start,2),flush=True)
        finally:
            s.parts['core']=reader
    return logs


def main():
    import signal
    mode,*args=sys.argv[1:]
    require(mode in ('freeze','run'),'mode')
    folder,weights,c3,root,dest=map(Path,args)
    start=time.monotonic()
    if mode=='run':
        write(dest/'started.json',dict(time=time.time(),plan=pin(read(dest/'freeze.json'))))
        signal.alarm(LIMIT)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    plan,tok,systems,tools=prepare(folder,weights,c3,root)
    if mode=='freeze':
        dest.mkdir(exist_ok=False,parents=True)
        write(dest/'freeze.json',plan)
        print(pin(plan),len(plan['rows']),len(plan['reader_rows']))
        return
    require(pin(plan)==pin(read(dest/'freeze.json')),'plan drift')
    logs=collect(plan,tok,systems,tools,dest,start)
    raw=json.dumps(dict(plan=plan,logs=logs),sort_keys=True,allow_nan=False).encode()
    with (dest/'raw.json.gz').open('xb') as f:
        f.write(gzip.compress(raw,compresslevel=4,mtime=0))
    write(dest/'done.json',dict(seconds=time.monotonic()-start,archive=digest((dest/'raw.json.gz').read_bytes())))
    signal.alarm(0)


if __name__=='__main__':
    main()
