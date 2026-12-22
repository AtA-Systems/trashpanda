"""Compare every concurrent W2 action to W1 and reduce shared-device telemetry offline."""
from pathlib import Path
import gzip
import json
import math
import statistics
import sys
import torch

from . import ms5ew2_prepare as prep, ms5ew2_gpu as g
from .ms5c2_report import read,write


def convert(folder,out):
    data = torch.load(folder/'evidence.pt',map_location='cpu',weights_only=True)
    rows = {k:t.numpy().tobytes().hex() for k,t in data['actions'].items()}
    payload = dict(plan=read(folder/'plan.json'),summary=data['summary'],outputs=rows)
    with out.open('xb') as f:
        f.write(gzip.compress(json.dumps(payload,sort_keys=True,allow_nan=False).encode(),mtime=0))


def verify(path):
    raw = path.read_bytes()
    data = json.loads(gzip.decompress(raw))
    plan,info = data['plan'],data['summary']
    rows = list(prep.s.schedule())
    original = prep.archive()
    g.require(plan==dict(prep.configuration(rows),payload=plan['payload']),'source/input drift')
    g.require(info['plan']==g.sha((json.dumps(plan,sort_keys=True)+'\n').encode()),'plan')
    lanes = info['lanes']
    g.require(set(lanes)==set(data['outputs'])=={f'{s}-{b}' for s in g.SEEDS for b in g.WIDTHS},'partial')
    checks,counts = {},{}
    for seed in g.SEEDS:
        expected = prep.target(original,seed)
        for b in g.WIDTHS:
            key = f'{seed}-{b}'
            lane = lanes[key]
            observed = torch.frombuffer(bytearray.fromhex(data['outputs'][key]),dtype=torch.uint8).view(2,g.N,39)
            g.require(lane['weight']==original['plan']['weights'][str(seed)],'weight change')
            mismatches = (observed!=expected).any(-1).sum(1).tolist()
            # Reconstruct every repetition and all trailing padding to verify the device output hash.
            padded = torch.nn.functional.pad(observed,(0,0,0,g.WAVES*32-g.N))
            all_y = padded.view(2,g.WAVES,32,39).transpose(0,1).repeat_interleave(b//64,dim=1)
            matches_hash = g.tensor_hash(all_y)==lane['full_hash']
            t = (lane['stop_ms']-lane['start_ms'])/1000
            g.require(0<t<=1.05*info['elapsed'] and len(lane['samples_ms'])==14,'timing')
            g.require(all(len(v)==3 and all(math.isfinite(x) and x>=0 for x in v) for v in lane['samples_ms']),'events')
            checks[key] = dict(mismatches=mismatches,all_replicas=matches_hash and lane['repeat_errors']==0,
                               finite=bool((observed[:,:,38]==1).all()),
                               local_exact=not any(lane['isolated']+lane['renamed']+lane['reordered']),
                               cpu_exact=not any(lane['cpu_diff']),
                               batch_exact=lane['probe_hash']==lanes[f'{seed}-64']['probe_hash'])
            counts[key] = dict(requests=2*g.N*(b//64),seconds=t,
                               median_ms=[statistics.median(x) for x in zip(*lane['samples_ms'])],
                               max_delta=lane['cpu_max_abs'])
    overlap = (min(v['stop_ms'] for v in lanes.values())-max(v['start_ms'] for v in lanes.values()))/1000
    samples = [tuple(map(int,v.split(',')[-2:])) for v in info['telemetry'] if v.strip()]
    g.require('T4' in info['device'] and samples and 0<info['issued']<=info['elapsed'],'hardware')
    requests = sum(v['requests'] for v in counts.values())
    reps = sum(b//64 for b in g.WIDTHS)*len(g.SEEDS)
    calls = (26138+13581)*reps
    parity = all(not any(x['mismatches']) and x['local_exact'] and x['all_replicas'] and x['finite']
                 for x in checks.values())
    return dict(raw=g.sha(raw),plan=info['plan'],hardware={k:info[k] for k in ('device','python','torch','cuda','capacity','peak')},
                elapsed=info['elapsed'],issued=info['issued'],common_seconds=overlap,
                samples=len(samples),mean_busy=statistics.mean(v[0] for v in samples),max_mib=max(v[1] for v in samples),
                checks=checks,lanes=counts,parity=parity,requests=requests,requests_per_second=requests/info['elapsed'],
                physical=2*g.WAVES*sum(g.WIDTHS)*len(g.SEEDS),w1_logical_if_parity=calls,
                concurrent=overlap>0,projected_seconds=1737120*info['elapsed']/requests)


if __name__=='__main__':
    torch.set_num_threads(1)
    path,out,*source = map(Path,sys.argv[1:])
    if source:
        convert(source[0],path)
    result = verify(path)
    if out.exists():
        g.require(read(out)==result,'receipt drift')
    else:
        write(out,result)
    print({k:v for k,v in result.items() if k not in ('lanes','checks')})
