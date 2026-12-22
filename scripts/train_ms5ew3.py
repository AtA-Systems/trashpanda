"""W3: single-use full-workload preflight and three parallel independent CUDA fits."""
import argparse
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import zipfile

import numpy as np
import torch

from trashpanda.cognition.tool_core import ToolCore
from . import ms5ew2_gpu as gpu, ms5ew3_eval as ev, ms5ew3_fit as fit

require = gpu.require
STEPS = 200000
INTERVAL = 5000
RESERVE = 240
SEEDS = ('18001','18002','18003')


def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def canonical(x):
    def scalar(value):
        if isinstance(value,np.integer):
            return int(value)
        raise TypeError(type(value).__name__)
    return json.dumps(x,sort_keys=True,allow_nan=False,default=scalar).encode()


def log(event,**fields):
    print(canonical(dict(event=event,**fields)).decode(),flush=True)


def configure():
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','cuBLAS setting')
    require(torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0),'T4 required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    prop=torch.cuda.get_device_properties(0)
    return dict(gpu=prop.name,capacity=prop.total_memory,torch=str(torch.__version__),cuda=torch.version.cuda,
                python=platform.python_version(),numpy=np.__version__)


def inputs(folder,expected):
    plan=json.loads((folder/'freeze.json').read_bytes())
    require(gpu.sha(canonical(plan))==expected,'freeze identity')
    require(plan['updates']==STEPS and plan['interval']==INTERVAL and plan['validation_width']==ev.WIDTH
            and list(map(str,plan['seeds']))==list(SEEDS) and plan['seconds']==10800,'schedule')
    for name,h in plan['sources'].items():
        require(file_sha(Path(name))==h,'source '+name)
    inv=plan['inventory']
    require(set(inv['files'])=={'train.pt','preflight.pt','validation.pt','init.pt'},'unapproved file')
    for name,h in inv['files'].items():
        require(file_sha(folder/name)==h,'input '+name)
    pack=torch.load(folder/'init.pt',map_location='cpu',weights_only=True)
    nets={}
    for seed in SEEDS:
        net=ToolCore().eval()
        net.load_state_dict(pack['models'][seed],strict=True)
        require(gpu.fingerprint(net)==inv['weights'][seed],'initialization mismatch')
        nets[seed]=net.cuda()
    return inv,nets,pack


@torch.no_grad()
def isolation(models,streams,pack,meta):
    table=gpu.constants(meta,'cuda')[0]
    tests={}
    torch.cuda.synchronize()
    for k,m in models.items():
        with torch.cuda.stream(streams[k]):
            checks=[]
            probes=pack['probes']
            for t in (probes,probes.flip(0),pack['renamed'],probes[:1]):
                buf=torch.nn.functional.pad(t,(0,0,0,ev.WIDTH-len(t))).cuda()
                checks.append(tuple(y[:len(t)] for y in gpu.logits(m,buf[:,:64].reshape(-1,8,8),buf[:,64:],table)))
            tests[k]=checks
    torch.cuda.synchronize()
    out={}
    for k,(base,reverse,renamed,solo) in tests.items():
        require(not any(gpu.bitdiff(base,[x.flip(0) for x in reverse])+gpu.bitdiff(base,renamed)+
                        gpu.bitdiff([x[:1] for x in base],solo)),'inference instability')
        out[k]=[gpu.tensor_hash(t) for t in base]
    return out


def assess(results,data,control=False):
    traces,losses,seconds=results
    scores={}
    for k,t in traces.items():
        if not control:
            require(torch.equal(t[:,:8],t[:,8:16]) and torch.equal(t[:,21:29],t[:,29:37]),'action override')
            require(math.isfinite(losses[k]),'nonfinite loss')
        sc=json.loads(canonical(ev.score(t,data)))
        require(sc['errors']['nonfinite']==0,'nonfinite prediction')
        if control:
            require(sc['correct']==len(t) and sc['counts']==[32,32,32,8] and sc['costs']['core_calls']==3343168,
                    'control workload mismatch')
        scores[k]=dict(score=sc,loss=losses[k],trace=gpu.tensor_hash(t))
    return dict(seconds=seconds,starts=scores)


def snapshot(dest,record,nets,state,observations):
    """One immutable optimizer boundary, with all observations (not recomputed labels)."""
    record['weights']={k:gpu.fingerprint(m) for k,m in nets.items()}
    record['peak']=torch.cuda.max_memory_allocated()
    memory=io.BytesIO()
    torch.save(dict(models={k:m.state_dict() for k,m in nets.items()},optimizer=state),memory)
    record['checkpoint']=gpu.sha(memory.getbuffer())
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        z.writestr('record.json',canonical(record))
        z.writestr('checkpoint.pt',memory.getvalue())
        for name,results in observations.items():
            for k,t in results[0].items():
                z.writestr(f'{name}-{k}.u8',t.numpy().T.tobytes())
    return file_sha(dest)


def publish(dest,h,relay):
    if not relay:
        return
    log('boundary',name=dest.name,size=dest.stat().st_size,sha256=h)
    with dest.open('rb') as f:
        while chunk:=f.read(384*1024):
            sys.stdout.buffer.write(b'W3 '+base64.b64encode(chunk)+b'\n')
    sys.stdout.buffer.flush()
    log('complete',sha256=h)
    require(sys.stdin.readline().strip()=='ACK '+h,'boundary not durably acknowledged')


def initial_forecast(pair_seconds,probe_seconds,io_seconds):
    # Concurrent paired block includes six streams vs three for validation.
    # Budget 60% of its wall, plus 5x the measured training probe, and at
    # least 45 s per round for reduction, archive, transfer and Drive commit.
    per=.60*pair_seconds+5*probe_seconds+max(45.,io_seconds+12.)
    return dict(round_seconds=per,remaining=40*per*1.10+RESERVE)


def gate(deadline,estimate):
    left=deadline-time.time()
    log('budget',remaining=left,forecast=estimate)
    require(left>=estimate,'insufficient time remaining; retain evidence and stop')


def run(folder,root,expected,deadline,relay):
    require(0<deadline-time.time()<=10800,'expired or oversized deadline')
    root.mkdir(exist_ok=False)
    runtime=configure()
    log('hardware',**runtime)
    inv,nets,pack=inputs(folder,expected)
    streams={k:torch.cuda.Stream() for k in SEEDS}
    meta=inv['meta']
    def load(name):
        return torch.load(folder/(name+'.pt'),map_location='cpu',weights_only=True)
    train=load('train')
    public=load('preflight')
    require(tuple(train.shape)==(STEPS,24,72),'training shape')
    checks=isolation(nets,streams,pack,meta)
    log('isolation',hashes=checks)
    probe=fit.probe(nets,streams,train,meta)
    require(probe['eager_exact'] and probe['restore_exact'] and probe['unchanged'] and probe['finite']
            and probe['updates']==1000 and probe['overlap']>1,'optimizer check')
    log('probe',**probe)
    actual,shadow=ev.evaluate_pair(nets,streams,public,meta)
    wall=actual[2]
    log('preflight-measured',seconds=wall)
    tick=time.monotonic()
    record=dict(step=0,plan=expected,runtime=runtime,isolation=checks,probe=probe,timing=ev.last_timing,
                actual=assess(actual,public),control=assess(shadow,public,True))
    require(ev.last_timing['overlap_ms']>0 and len(ev.last_timing['lanes'])==6,'no concurrent preflight')
    for k in SEEDS:
        require(torch.equal(actual[0][k][:,:8],shadow[0][k][:,:8]),'initial action drift')
        require(gpu.fingerprint(nets[k])==inv['weights'][k],'preflight changed weights')
    del public
    # Establish a zero-step recoverable boundary on the original starts.
    for m in nets.values():
        m.train().requires_grad_(True)
    engine=fit.ParallelFit(nets,streams,train,meta)
    path=root/'000000.zip'
    h=snapshot(path,record,nets,engine.state_dict(),dict(actual=actual,control=shadow))
    require(record['weights']==inv['weights'],'capture changed weights')
    publish(path,h,relay)
    del actual,shadow
    io_seconds=time.monotonic()-tick
    forecast=initial_forecast(wall,probe['seconds'],io_seconds)
    log('preflight',wall=wall,io=io_seconds,**forecast)
    require(wall<=600,'full paired validation preflight cost')
    gate(deadline,forecast['remaining'])
    validation=load('validation')
    durations=[]
    for step in range(INTERVAL,STEPS+1,INTERVAL):
        begin=time.monotonic()
        update=engine.advance(step-INTERVAL,step)
        require(update['finite'] and update['overlap']>1,'training lanes')
        for m in nets.values():
            m.eval()
        observed=ev.evaluate(nets,streams,validation,meta)
        scores=assess(observed,validation)
        require(ev.last_timing['overlap_ms']>0,'no validation overlap')
        for m in nets.values():
            m.train()
        record=dict(step=step,plan=expected,update=update,timing=ev.last_timing,actual=scores)
        path=root/f'{step:06d}.zip'
        h=snapshot(path,record,nets,engine.state_dict(),dict(actual=observed))
        del observed
        publish(path,h,relay)
        durations.append(time.monotonic()-begin)
        log('snapshot',step=step,seconds=durations[-1],train=update['seconds'],evaluation=scores['seconds'],
            counts={k:v['score']['counts'] for k,v in scores['starts'].items()})
        if step<STEPS:
            # Never extend the initial deadline. Reforecast from completed rounds.
            remaining=(STEPS-step)//INTERVAL
            gate(deadline,remaining*sum(durations)/len(durations)*1.03+RESERVE)
    log('finished',steps=STEPS,remaining=deadline-time.time())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('plan_hash')
    p.add_argument('deadline',type=float)
    p.add_argument('--relay',action='store_true',help='require checkpoint acknowledgements on stdin')
    args=p.parse_args()
    run(args.folder,args.output,args.plan_hash,args.deadline,args.relay)
