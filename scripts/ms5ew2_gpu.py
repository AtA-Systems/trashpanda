"""E.W2: concurrent untrained specialist throughput on a sealed, valid W1 sandbox.

No split, fitting, online service, task-specific changes to production, or language models.
"""
from pathlib import Path
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import torch
from torch.nn import functional as F

from trashpanda.cognition.tool_core import ToolCore

WIDTHS = (64,256,512,1024)
SEEDS = (18001,18002,18003)
N = 13581
WAVES = (N+31)//32


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def tensor_hash(t):
    return sha(t.detach().cpu().contiguous().numpy().tobytes())


def fingerprint(net):
    return sha(json.dumps({k:tensor_hash(t) for k,t in net.state_dict().items()},sort_keys=True).encode())


def constants(meta,device):
    table = torch.eye(128,device=device)
    table[0].zero_()
    banks = torch.zeros(2,128,device=device,dtype=torch.bool)
    for i,name in enumerate(('objects','colors')):
        banks[i,meta[name]] = True
    return table,banks,meta['positive'],meta['conflict'],meta['missing']


def logits(net,grid,state,table):
    # Arithmetic equivalent to ToolCore on prevalidated categorical IDs. No
    # data-dependent CPU synchronization during replay. State is [kind,o,c,r].
    fields = F.embedding(grid,table)
    payload = F.embedding(state[:,1:],table)
    data = torch.cat((payload[:,0].sum(-1,keepdim=True),payload[:,1:].flatten(1)),1)
    token = net.norm(net.payload(data))+net.state_kind(state[:,0])
    reduced = torch.cat((fields[:,:,:2].flatten(2),fields[:,:,2].sum(-1,keepdim=True),fields[:,:,3:].flatten(2)),2)
    query = fields @ fields[:,-1:].transpose(-1,-2)
    returned = payload[:,None] @ fields.transpose(-1,-2)
    x = net.record(reduced)+net.match(query.flatten(2))+net.return_match(returned.flatten(2))
    kinds = torch.cat((net.kind.weight[:1].expand(7,-1),net.kind.weight[1:]))
    x = torch.cat((net.norm(x)+kinds,token[:,None],net.answers.weight.expand(len(grid),-1,-1)),1)
    pad = F.pad(grid[:,:,0]==0,(0,6),value=False)
    for layer in net.blocks:
        x = layer(x,src_key_padding_mask=pad)
    y = x[:,-5:]
    return net.action(y[:,0]),net.pointers(y[:,0]).reshape(-1,2,64),net.output(y)


def propose(outputs,grid):
    a,p,y = outputs
    ids = grid.flatten(1)
    # Sum in field order in binary64; keep the earliest tied position. No
    # type mask. All 64 positions, including repeats and padding, compete.
    probs = p.softmax(-1).double()
    equal = ids[:,:,None]==ids[:,None,:]
    mass = torch.bmm(probs,equal.double())
    keys = ids.gather(1,mass.argmax(-1))
    call = a.argmax(-1,keepdim=True)
    action = torch.cat((call,keys*call,y.argmax(-1)*(1-call)),1)
    finite = torch.isfinite(a).all(1)&torch.isfinite(p).flatten(1).all(1)&torch.isfinite(y).flatten(1).all(1)
    return action,finite


def reference(grid,state,params):
    # Separate scripted driver, never a feature or correction for the specialist.
    _,_,positive,conflict,missing = params
    query = grid[:,7,2:4]
    match = (grid[:,:7,2:4]==query[:,None]).all(2)&(grid[:,:7,0]!=0)
    rooms = torch.cat((grid[:,:7,5],state[:,3:4]),1)
    pos = match & (grid[:,:7,6]==positive)
    hit = (state[:,0]==1)&(state[:,1:3]==query).all(1)
    supported = torch.cat((pos,hit[:,None]),1)
    room = (rooms*supported).amax(1)
    clash = ((rooms!=room[:,None])&supported).any(1)|((rooms[:,:7]==room[:,None])&(match&~pos)).any(1)
    answer = torch.where(room==0,missing,torch.where(clash,conflict,room))
    call = ((room==0)&(state[:,0]==0)).long()
    zero = torch.zeros_like(call)
    return torch.stack((call,query[:,0]*call,query[:,1]*call,answer*(1-call),1-call,zero,zero,zero),1)


def status(action,banks,second):
    # 0 valid terminal, 1 invalid terminal, 2 invalid request, 3 repeated request, 4 dispatch.
    ids = action[:,3:]
    end = ids==1
    valid = end.any(1)&(ids[:,0]>1)&~((ids==0)&(end.cumsum(1)==0)).any(1)&(ids<118).all(1)
    allowed = banks[0,action[:,1]] & banks[1,action[:,2]]
    return torch.where(action[:,0]==0,(~valid).long(),torch.where(allowed,3 if second else 4,2))


def source(action,dispatch,store):
    key = action[:,1:3]
    records = store[:,:6].reshape(-1,2,3)
    matched = (records[:,:,:2]==key[:,None]).all(2)
    room = (records[:,:,2]*matched).amax(1)
    fault = (store[:,6:8]==key).all(1)&(store[:,10]!=0)
    payload = torch.where(fault[:,None],store[:,8:11],torch.cat((key,room[:,None]),1))
    hit = dispatch & (payload[:,2]!=0)
    kind = torch.where(hit,1,2)*dispatch
    return torch.cat((kind[:,None],payload*hit[:,None]),1)


def step(net,x,params):
    # x is one packed transfer, not a model input. Only grid/state enter logits().
    x = x.long()
    grid = x[:,:64].reshape(-1,8,8)
    control = x[:,75:76].bool()
    active = x[:,76].bool()
    initial = torch.zeros_like(x[:,:4])
    first,ok = propose(logits(net,grid,initial,params[0]),grid)
    action = torch.where(control,reference(grid,initial,params),first)
    code = status(action,params[1],False)
    dispatch = (code==4)&active
    state = source(action,dispatch,x[:,64:75])
    # Static graph: second-turn lanes without a dispatch see only zero padding.
    second_grid = grid*dispatch[:,None,None]
    second,ok2 = propose(logits(net,second_grid,state,params[0]),second_grid)
    final = torch.where(control,reference(second_grid,state,params),second)
    end = status(final,params[1],True)
    result = torch.cat((first,action,code[:,None],state,second*dispatch[:,None],
                        final*dispatch[:,None],(end*dispatch)[:,None],(ok&ok2)[:,None]),1)
    return (result*active[:,None]).byte()


def layout(inputs,width):
    require(inputs.shape==(N,75) and width in WIDTHS,'input shape')
    x = F.pad(inputs,(0,2,0,WAVES*32-N))
    x[:N,76] = 1
    x = x.reshape(WAVES,32,77).repeat(1,width//32,1)
    x[:,width//2:,75] = 1
    return x.contiguous()


def summarize(y):
    full = y.reshape(WAVES,2,-1,32,39)
    repeats = int((full!=full[:,:,:1]).any(-1).sum())
    single = full[:,:,0].transpose(0,1).reshape(2,-1,39)
    require(not single[:,N:].any(),'nonzero padding output')
    return single[:,:N].contiguous(),repeats,tensor_hash(y)


def load(root):
    plan = json.loads((root/'plan.json').read_bytes())
    for path,h in plan['files'].items():
        require(sha((root/path).read_bytes())==h,'source drift '+path)
    require(sha((root/'inputs.pt').read_bytes())==plan['payload'],'input drift')
    payload = torch.load(root/'inputs.pt',map_location='cpu',weights_only=True)
    return plan,payload


class Lane:
    def __init__(self,seed,width,payload,params):
        self.key = f'{seed}-{width}'
        self.width = width
        self.stream = torch.cuda.Stream()
        self.net = ToolCore().eval().requires_grad_(False)
        self.net.load_state_dict(payload['models'][str(seed)],strict=True)
        self.net.cuda()
        self.params = params
        self.inputs = layout(payload['inputs'],width).pin_memory()
        self.outputs = torch.empty(WAVES,width,39,dtype=torch.uint8,pin_memory=True)
        self.x = self.inputs[0].cuda()
        self.graph = torch.cuda.CUDAGraph()
        self.start = torch.cuda.Event(enable_timing=True)
        self.stop = torch.cuda.Event(enable_timing=True)
        self.profile = []

    def enqueue(self,i):
        with torch.cuda.stream(self.stream):
            if not i:
                self.start.record()
            if i%32==0:
                a,b,c,d = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                self.profile.append((a,b,c,d))
                a.record()
            self.x.copy_(self.inputs[i],non_blocking=True)
            if i%32==0:
                b.record()
            self.graph.replay()
            if i%32==0:
                c.record()
            self.outputs[i].copy_(self.y,non_blocking=True)
            if i%32==0:
                d.record()
            if i==WAVES-1:
                self.stop.record()


def probe(lane,payload):
    # All probe kernels are enqueued on each lane without host reads between launches.
    base = payload['probes'].to('cuda',non_blocking=True)
    reverse = payload['renamed'].to('cuda',non_blocking=True)
    out = []
    for t in (base,base.flip(0),reverse,base[:1]):
        t = F.pad(t,(0,0,0,lane.width-len(t)))
        out.append(tuple(v[:len(base)] for v in logits(lane.net,t[:,:64].reshape(-1,8,8),t[:,64:],lane.params[0])))
    return out


def bitdiff(a,b):
    return [int((x.contiguous().view(torch.int32)!=y.contiguous().view(torch.int32)).sum())
            for x,y in zip(a,b,strict=True)]


def run(root):
    plan,payload = load(root)
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','cuBLAS')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    props = torch.cuda.get_device_properties(0)
    require('T4' in props.name,'wrong accelerator')
    params = constants(plan['meta'],'cuda')
    lanes = [Lane(seed,width,payload,params) for width in WIDTHS for seed in SEEDS]
    torch.cuda.synchronize()
    print('loaded',props.name,len(lanes),flush=True)
    # Warm every shape on its own stream; capture records commands, not timings.
    for _ in range(3):
        for lane in lanes:
            with torch.cuda.stream(lane.stream):
                lane.y = step(lane.net,lane.x,params)
    torch.cuda.synchronize()
    for lane in lanes:
        with torch.cuda.graph(lane.graph,stream=lane.stream):
            lane.y = step(lane.net,lane.x,params)
    for lane in lanes:
        with torch.cuda.stream(lane.stream):
            lane.checks = probe(lane,payload)
    torch.cuda.synchronize()
    print('captured all lanes',flush=True)
    telemetry = root/'util.csv'
    epoch = torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    with telemetry.open('x') as out:
        smi = subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used',
                                '--format=csv,noheader,nounits','-lms','250'],stdout=out)
        try:
            start = time.monotonic()
            epoch.record()
            for lane in lanes:
                lane.stream.wait_event(epoch)
            for i in range(WAVES):
                for lane in lanes:
                    lane.enqueue(i)
            issued = time.monotonic()-start
            torch.cuda.synchronize()
            elapsed = time.monotonic()-start
        finally:
            smi.terminate()
            smi.wait(timeout=10)
    peak = torch.cuda.max_memory_allocated()
    print('all streams complete',elapsed,flush=True)
    evidence,report = {},{}
    for lane in lanes:
        y,duplicates,output_hash = summarize(lane.outputs)
        base,rev,rename,isolated = lane.checks
        cpu = tuple(t.cpu() for t in base)
        seed = lane.key.split('-')[0]
        probe_cpu = payload['cpu'][seed]
        report[lane.key] = dict(start_ms=epoch.elapsed_time(lane.start),stop_ms=epoch.elapsed_time(lane.stop),
            samples_ms=[[a.elapsed_time(b),b.elapsed_time(c),c.elapsed_time(d)] for a,b,c,d in lane.profile],
            repeat_errors=duplicates,full_hash=output_hash,weight=fingerprint(lane.net),
            reordered=bitdiff(base,[t.flip(0) for t in rev]),renamed=bitdiff(base,rename),
            isolated=bitdiff([v[:1] for v in base],[v[:1] for v in isolated]),
            cpu_diff=bitdiff(cpu,probe_cpu),cpu_max_abs=[float((x-y0).abs().max()) for x,y0 in zip(cpu,probe_cpu)],
            probe_hash=[tensor_hash(t) for t in cpu])
        evidence[lane.key] = y
    summary = dict(plan=sha((root/'plan.json').read_bytes()),device=props.name,capacity=props.total_memory,
                   python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
                   elapsed=elapsed,issued=issued,peak=peak,telemetry=telemetry.read_text().splitlines(),lanes=report)
    torch.save(dict(summary=summary,actions=evidence),root/'evidence.pt')
    print('evidence',sha((root/'evidence.pt').read_bytes()),flush=True)


if __name__=='__main__':
    with torch.no_grad():
        run(Path('.'))
