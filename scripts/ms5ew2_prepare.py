"""Local, portable W2 preparation. Regenerate the locked W1 starts, not a refit."""
import gzip
import json
from pathlib import Path
import sys

import torch

from . import ms5ew_preflight as prior, ms5ew2_gpu as gpu
from .ms5d_data import require
from .run_ms5a import checked

s = prior.s
W1 = '1fee6be3fb954d1fa365a9252b975c0909fb88879c50af60421fd98b51c352eb'
FILES = ['scripts/ms5ew2_gpu.py','scripts/ms5ew2_prepare.py','scripts/ms5ew2_verify.py',
         'tests/test_ms5ew2_gpu.py','docs/experiments/cognition-ms5ew2.md',
         'src/trashpanda/__init__.py','src/trashpanda/config.py','src/trashpanda/cognition/__init__.py',
         'src/trashpanda/cognition/interfaces.py','src/trashpanda/cognition/lookup.py',
         'src/trashpanda/cognition/tool_core.py']
META = dict(objects=sorted(s.DOMAIN.objects),colors=sorted(s.DOMAIN.colors),positive=s.INDEX['+'],
            conflict=s.INDEX[s.world.b.CONFLICT],missing=s.INDEX[s.world.b.MISSING])


def archive():
    return json.loads(gzip.decompress(checked(Path('reports/cognition/ms5ew1.json.gz'),W1)))


def packed(r):
    records = [(*key,v) for key,v in sorted(r.source.records.items())]
    require(len(records)<=2,'map overflow')
    fault = [0]*5 if not r.fault else [r.request.object_id,r.request.color_id,r.fault.object_id,
                                       r.fault.color_id,r.fault.room_id]
    return [i for row in r.grid for i in row]+[i for row in records for i in row]+[0]*(6-3*len(records))+fault


def state(r):
    x = r.dispatch(r.request)
    return [1,x.object_id,x.color_id,x.room_id] if type(x) is s.Hit else [2,0,0,0]


def probes(rows):
    controls = prior.controls(rows)
    return torch.tensor([packed(r)[:64]+[0]*4 for r in controls]+
                        [packed(r)[:64]+state(r) for r in controls if r.expected[0]])


def action(item):
    if item['kind']=='finish':
        return [0,0,0,*item['ids']]
    return [1,item['object'],item['color'],0,0,0,0,0]


def expected(obs):
    trace,net = obs
    first = action(net[0])+action(trace['actions'][0])
    status = {None:0,'invalid_answer':1,'invalid_lookup':2,'repeated_lookup':3}[trace['error']]
    if not trace['lookups']:
        return first+[status]+[0]*21+[1]
    hit, = trace['responses']
    reply = [2,0,0,0] if hit['kind']=='miss' else [1,hit['object'],hit['color'],hit['room']]
    return first+[4]+reply+action(net[1])+action(trace['actions'][1])+[status,1]


def target(old,seed):
    runs = old['raw'][str(seed)]['runs']
    return torch.tensor([[expected(obs) for fam in prior.SIZES for obs in runs[mode][fam]['observations']]
                         for mode in ('actual','control')],dtype=torch.uint8)


def configuration(rows):
    return dict(files={f:gpu.sha(Path(f).read_bytes()) for f in FILES},meta=META,w1=W1,
                panel=s.schedule_hash(rows),widths=list(gpu.WIDTHS),seeds=list(gpu.SEEDS),waves=gpu.WAVES)


@torch.no_grad()
def prepare(dest):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    old = archive()
    rows = list(s.schedule())
    plan = configuration(rows)
    require(plan['panel']==old['plan']['panel'] and len(rows)==gpu.N,'panel drift')
    models,cpu = {},{}
    inputs = torch.tensor([packed(r) for r in rows],dtype=torch.int32)
    probe = probes(rows)
    renamed = probes([r.renamed() for r in rows])
    params = gpu.constants(META,'cpu')
    for seed in gpu.SEEDS:
        net = prior.init(seed)
        key = str(seed)
        require(gpu.fingerprint(net)==old['plan']['weights'][key],'weight mismatch')
        models[key] = net.state_dict()
        padded = torch.nn.functional.pad(probe,(0,0,0,64-len(probe)))
        cpu[key] = tuple(y[:len(probe)].clone() for y in gpu.logits(net,padded[:,:64].reshape(-1,8,8),padded[:,64:],params[0]))
        require([gpu.tensor_hash(y) for y in cpu[key]]==old['raw'][key]['isolation']['hashes'][:3],'probe drift')
        # Compare complete 64-lane mixed stream with the sealed baseline, not only a sample.
        results = torch.stack([gpu.step(net,x,params) for x in gpu.layout(inputs,64)])
        actual,errors,_ = gpu.summarize(results)
        require(errors==0 and torch.equal(actual,target(old,seed)),'CPU action parity')
    dest.mkdir(exist_ok=False,parents=True)
    torch.save(dict(models=models,cpu=cpu,inputs=inputs,probes=probe,renamed=renamed),dest/'inputs.pt')
    plan['payload'] = gpu.sha((dest/'inputs.pt').read_bytes())
    (dest/'plan.json').write_text(json.dumps(plan,sort_keys=True)+'\n')
    print(gpu.sha((dest/'plan.json').read_bytes()),plan['payload'])


if __name__=='__main__':
    prepare(Path(sys.argv[1]))
