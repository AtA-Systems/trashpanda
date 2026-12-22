"""Separate one-shot CPU context diagnostic. No core, retraining or E.2 rescore."""
from itertools import permutations, product
import gzip
import json
from pathlib import Path
import platform
import sys
import time

import tokenizers
import torch

from . import ms5e2_forensics as f
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .ms5d_data import require
from .run_ms5a import checked, fingerprint
from .s18b_prepare import encode_text, digest

g = f.gate
b = g.b
FRAMES = (893,7901,1156,1228)
ANCHORS = (797,893,941,1156,1204,1228,7901,845,7997)
WIDTH = {'en':77,'es':86}
FILES = ('scripts/ms5e2_context.py','scripts/ms5e2_context_report.py','scripts/ms5e2_forensics.py',
         'docs/experiments/cognition-ms5e2-context.md','tests/test_ms5e2_context.py')


def panel(old):
    rows = []
    for frame in FRAMES:
        base = old[frame][1]
        alt = 'blanket' if frame in FRAMES[:2] else 'towel'
        for n,p in permutations(b.ROOMS,2):
            variants = []
            for a,c in product(('notebook',alt),repeat=2):
                facts = []
                for x in base:
                    obj = x[2]
                    if obj == 'notebook':
                        obj = a if x[3] == base[4][3] else c
                    key = (obj,x[3])
                    require(key in b.KEYS, 'non-retired item')
                    facts.append(b.fact(key,n if x[5] == base[0][5] else p,x[6]))
                require(len({x[2:4] for x in facts}) == 3, 'key collision')
                variants.append((a,c,facts))
            if any(frozenset((n,p)) in g.inv.BLOCKED[x[2:4]] for _,_,v in variants for x in v):
                continue
            for pos,order in product((3,4,5), ('base','12','16')):
                for a,c,v in variants:
                    facts = v.copy()
                    facts[pos-1],facts[4] = facts[4],facts[pos-1]
                    if order != 'base':
                        j = int(order[1])-1
                        facts[0],facts[j] = facts[j],facts[0]
                    rows.append(((frame,n,p,pos,order,a,c),tuple(facts)))
    index = {v:i for i,(_,v) in enumerate(rows)}
    require(len(rows) == len(index), 'duplicate panel')
    return rows, [index[old[i][1]] for i in ANCHORS]


def prepare():
    archive = f.load('ms5e2-language.json.gz')
    original = archive['plan']
    old = f.load('ms5e1-traces.json.gz')['plan']
    tok = tokenizers.Tokenizer.from_str(old['codec_text'])
    passages,jobs = g.panel()
    require(pin(original) == archive['freeze'] and pin([(i,vars(c)) for i,c in jobs]) == original['panel'], 'old plan')
    rows,anchors = panel(passages)
    # Reposition nine anchors within two full control batches, never select by outcome.
    control = anchors + [i for i in range(len(rows)) if i not in anchors][:64-len(anchors)]
    batches,offsets = {},{}
    for lang,width in WIDTH.items():
        ids,starts = [],[]
        for (_,_,_,pos,_,_,_),facts in rows:
            text = b.render(facts,lang)
            seq = encode_text(tok,text)
            parts = [encode_text(tok,b.render([x],lang))[1:-1] for x in facts]
            require(seq[1:-1] == sum(parts,[]) and len(seq)<=width, 'sentence boundary/width')
            starts.append(1+sum(map(len,parts[:pos-1])))
            ids.append(seq+[0]*(width-len(seq)))
        for i in range(0,len(ids),4):
            for v in ids[i:i+4]:
                require(sum(x!=y for x,y in zip(v,ids[i])) in (0,2,4), 'object BPE width')
            require(len(set(starts[i:i+4])) == 1, 'object offset')
        batches[lang] = torch.tensor(ids)
        offsets[lang] = starts
    sources = {**original['sources'], **json.loads(checked(b.parent.PREFLIGHT,b.parent.SHA))['sources'],
               **json.loads(checked(Path('reports/cognition/ms5e2-symbolic.json'),g.SYMBOLIC))['sources']}
    for name,sha in sources.items():
        checked(Path(name),sha)
    sources.update({s:digest(Path(s).read_bytes()) for s in FILES})
    plan = dict(sources=sources, prior=archive['freeze'], states=original['states'], panel=pin(rows),
                rows=len(rows), anchors=anchors, control=control, chunk=64, seconds_cap=600,
                inputs={l:digest(t.numpy().tobytes()) for l,t in batches.items()}, offsets=pin(offsets))
    return plan,rows,batches,offsets,archive,old


@torch.inference_mode()
def observe(enc, tokens, rows, labels, plan, start):
    require(not enc.training, 'training mode')
    out = []
    for block,indices in enumerate((list(range(len(rows))),plan['control'],plan['control'][::-1])):
        for j in range(0,len(indices),64):
            require(time.monotonic()-start < plan['seconds_cap'], 'time cap')
            ix = indices[j:j+64]
            batch = tokens[ix]
            if block and batch.shape[1] == 77:
                require(not batch[:,-1].any(), 'control truncation')
                batch = batch[:,:76].contiguous()
            logits = enc(batch,False)
            ids = g.argmax(logits).tolist()
            for k,i in enumerate(ix):
                (_,n,p,pos,*_),_ = rows[i]
                place,sign = logits[k,pos-1,5:7]
                def margin(v,x,y):
                    return float(v[labels.index(x)]-v[labels.index(y)])
                def best(v,x):
                    a = labels.index(x)
                    return float(v[a]-torch.cat((v[:a],v[a+1:])).max())
                out.append([ids[k],margin(sign,'+','-'),margin(place,p,n),best(sign,'+'),best(place,p)])
    return out


def main():
    action,folder,weights,c3,dest = sys.argv[1:]
    require(action in ('freeze','run'), 'freeze or run')
    dest = Path(dest)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    plan,rows,batches,_,_,old = prepare()
    manifest,tok,systems,states = g.prior.readers(Path(folder),Path(weights),Path(c3))
    require(states == plan['states'] and manifest['labels'] == old['labels'] and
            tok.to_str() == tokenizers.Tokenizer.from_str(old['codec_text']).to_str(), 'partner drift')
    plan['runtime'] = [platform.machine(),platform.python_version(),str(torch.__version__),tokenizers.__version__,2]
    print(pin(plan),len(rows),flush=True)
    if action == 'freeze':
        dest.mkdir(exist_ok=False)
        write(dest/'freeze.json',plan)
        return
    require(pin(plan)==pin(read(dest/'freeze.json')), 'freeze drift')
    write(dest/'started.json',dict(start=time.time(),freeze=pin(plan)))
    start = time.monotonic()
    raw = {}
    for seed,system in systems.items():
        before = fingerprint(system)
        with system.parts['core'].register_forward_pre_hook(b.parent.no_core):
            for lang,tokens in batches.items():
                key = f'{seed}-{lang}'
                raw[key] = observe(system.parts['enc_'+lang],tokens,rows,old['labels'],plan,start)
                write(dest/(key+'.json'),raw[key])
                print(key,time.monotonic()-start,flush=True)
        require(before==fingerprint(system), 'weight drift')
    seconds = time.monotonic()-start
    require(seconds <= plan['seconds_cap'], 'over time')
    with (dest/'raw.json.gz').open('xb') as fh:
        payload = dict(plan=plan,freeze=pin(plan),raw=raw,seconds=seconds)
        fh.write(gzip.compress(json.dumps(payload,sort_keys=True,allow_nan=False).encode(),mtime=0))


if __name__ == '__main__':
    main()
