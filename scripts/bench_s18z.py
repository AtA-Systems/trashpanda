"""Disposable 18Z throughput benchmark. Random inputs, no study weights or data."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
import tempfile

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch
from torch import nn
from torch.func import functional_call, stack_module_state, vmap
from torch.nn.attention import SDPBackend, sdpa_kernel
from scripts.s18b_model import _block, _padding, _reader
from scripts.s18b2_model import loss

SHAPES = ((96,2), (224,2), (184,4))
SEEDS = (18001,18002,18003,18101,18102,18103)
COUNTS = (478857,1976073,1948337)


class Direct(nn.Module):
    """18Y direct loss path only: discard no-op compositional inference outputs."""
    def __init__(self, width, depth, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.token = nn.Embedding(768,width,padding_idx=0)
            self.position = nn.Embedding(160,width)
            self.blocks = nn.ModuleList([_block(width) for _ in range(depth)])
            self.start = nn.Linear(width,1)
            self.unit = nn.Linear(width,944)
            self.prompts = nn.Embedding(64,width)
            self.read = _reader(width)
            self.key = nn.Linear(width,width,bias=False)
            self.pointer = nn.Linear(width,width)
            self.special = nn.Linear(width,2)
            self.direct = nn.Linear(width,118)

    def side(self, batch, query):
        tokens, units, starts, links, fields = batch
        pad = _padding(tokens.ne(0))
        x = self.token(tokens) + self.position.weight[:tokens.shape[1]]
        for block in self.blocks:
            x = block(x,src_key_padding_mask=pad)
        prompts = self.prompts.weight[-8:] if query else self.prompts.weight[:-8]
        read = self.read(prompts.expand(len(tokens),-1,-1),x,memory_key_padding_mask=pad)
        start = self.start(x).squeeze(-1)
        unit = self.unit(x).unflatten(-1,(8,118))
        scores = self.pointer(read) @ self.key(x).transpose(1,2) / (x.shape[-1]**.5)
        out = dict(start_logits=start,unit_logits=unit,
                   link_logits=torch.cat((scores,self.special(read)),-1).unflatten(1,(-1,8)),
                   fields=self.direct(read).unflatten(1,(-1,8)).softmax(-1))
        return loss(out,tokens,units,starts,links,fields,query)

    def forward(self, batch):
        return .5*(self.side(batch[0],False)+self.side(batch[1],True))


def dummy(seed,device,n=16):
    rng = torch.Generator().manual_seed(seed)
    result = []
    for length,events,minimum in ((134,7,30),(30,1,7)):
        tokens = torch.randint(3,768,(n,length),generator=rng)
        end = torch.randint(minimum,length,(n,),generator=rng)
        tokens[torch.arange(length)[None,:]>end[:,None]] = 0
        tokens[:,0] = 1
        tokens[torch.arange(n),end] = 2
        fields = torch.randint(1,118,(n,events,8),generator=rng)
        fields[:,4:] = 0
        links = torch.randint(1,minimum,(n,events,8),generator=rng)
        links[fields==0] = length
        starts = torch.zeros(n,length).scatter_(1,links.flatten(1).clamp_max(length-1),1.)
        units = torch.zeros(n,length,8,dtype=torch.long).scatter_(1,links.clamp_max(length-1),fields)
        result.append(tuple(t.to(device) for t in (tokens,units,starts,links,fields)))
    return tuple(result)


def stack(inputs):
    return tuple(tuple(torch.stack(parts) for parts in zip(*side)) for side in zip(*inputs))


class Group:
    def __init__(self,shape,seeds,device,capture=False):
        models = [Direct(*shape,seed) for seed in seeds]
        self.count = len(models)
        self.grouped = self.count>1
        self.base = models[0]
        if self.grouped:
            state, buffers = stack_module_state(models)
            if buffers:
                raise ValueError('unexpected buffers')
            self.params = {k:nn.Parameter(x.detach().to(device)) for k,x in state.items()}
            self.call = vmap(lambda p,x:functional_call(self.base,p,(x,),strict=True))
        else:
            self.params = dict(self.base.to(device).named_parameters())
        self.opt = torch.optim.AdamW(self.params.values(),lr=.0003,foreach=False,capturable=capture)

    def step(self,x):
        self.opt.zero_grad(set_to_none=True)
        losses = self.call(self.params,x) if self.grouped else self.base(x).view(1)
        losses.sum().backward()
        values = list(self.params.values())
        if self.grouped:
            # Never use one clip coefficient for multiple independent fits.
            norms = torch.stack([p.grad.reshape(self.count,-1).norm(dim=1) for p in values]).norm(dim=0)
            scale = (1./(norms+1e-6)).clamp_max(1.)
            for p in values:
                p.grad.mul_(scale.view(self.count,*([1]*(p.ndim-1))))
        else:
            norms = nn.utils.clip_grad_norm_(values,1.,foreach=False).view(1)
        self.opt.step()
        return torch.stack((losses.detach(),norms.detach()))


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def emit(state,**details):
    print('S16 '+json.dumps(dict(state=state,**details),allow_nan=False),flush=True)


def finite(group,steps):
    flags = []
    for p in group.params.values():
        st = group.opt.state[p]
        flags.extend((torch.isfinite(p).all(),torch.isfinite(st['exp_avg']).all(),
                      torch.isfinite(st['exp_avg_sq']).all()))
        if int(st['step'])!=steps:
            raise ValueError('optimizer cursor mismatch')
    if not torch.stack(flags).all():
        raise ValueError('nonfinite state')


def parity(shape,seeds,device,n=16):
    inputs = [dummy(4800+i,device,n) for i in range(len(seeds))]
    batched = Group(shape,seeds,device)
    combined = batched.step(stack(inputs))
    differences = []
    for i,seed in enumerate(seeds):
        ref = Group(shape,[seed],device)
        expected = ref.step(inputs[i])
        metrics = [(combined[:,i]-expected[:,0]).abs().max()]
        for k,p in ref.params.items():
            q = batched.params[k]
            for field in ('exp_avg','exp_avg_sq'):
                metrics.append((ref.opt.state[p][field]-batched.opt.state[q][field][i]).abs().max())
            metrics.append((p.detach()-q.detach()[i]).square().mean().sqrt())
        differences.append([metrics[0].item(),torch.stack(metrics[1::3]).max().item(),
                            torch.stack(metrics[2::3]).max().item(),torch.stack(metrics[3::3]).max().item()])
    maxima = [max(d) for d in zip(*differences)]
    return dict(max_errors=maxima,passed=all(x<=limit for x,limit in zip(maxima,(.001,1e-5,1e-7,3e-5))))


# (resident fits, fold equal shapes into six lanes, asynchronous streams, graph replay)
MODES = {'trio': (3,False,False,False), 'resident': (18,False,False,False),
         'streams': (18,False,True,False), 'batched': (18,True,False,False),
         'graph_trio': (3,False,False,True), 'graph_batched': (18,True,True,True),
         'graph_streams': (18,False,True,True)}
WINDOWS, SWEEPS = 5, 12


def run_mode(name):
    from torch import cuda
    setup()
    resident, batched, parallel, capture = MODES[name]
    start = time.monotonic()
    if batched:
        groups = [Group(shape,SEEDS,'cuda',capture) for shape in SHAPES]
    else:
        groups = [Group(shape,[seed],'cuda',capture) for seed in SEEDS[:resident//3] for shape in SHAPES]
    # Each step uses two languages shared across their three starts and architectures.
    ring = []
    for i in range(4):
        en,es = [dummy(7300+2*i+j,'cuda') for j in range(2)]
        ring.append([stack([en]*3+[es]*3)] if batched else [en,es])
    def data(i,j):
        return ring[i%4][0 if batched else ((i//3)%2 if resident==3 else j//9)]
    streams = [cuda.Stream() for _ in groups]
    controller = cuda.current_stream()
    static = [tuple(tuple(t.clone() for t in side) for side in data(0,j)) for j in range(len(groups))]
    cuda.synchronize()
    graphs, outputs = [], []
    # All modes use identical per-fit arithmetic except stacked vs scalar gradients
    # and capturable AdamW for graphs. Avoid scalar host reads inside timing loops.
    for j,group in enumerate(groups):
        with cuda.stream(streams[j]):
            for _ in range(3):
                group.step(static[j])
        streams[j].synchronize()
        if capture:
            graph = cuda.CUDAGraph()
            with cuda.graph(graph,stream=streams[j]):
                out = group.step(static[j])
            graphs.append(graph)
            outputs.append(out)
    cuda.synchronize()
    def tick(i):
        results = []
        for j,g in enumerate(groups):
            st = streams[j] if parallel else controller
            with cuda.stream(st):
                x = data(i,j)
                if capture:
                    for target,src in zip(static[j],x):
                        for a,b in zip(target,src):
                            a.copy_(b)
                    graphs[j].replay()
                    results.append(outputs[j])
                else:
                    results.append(g.step(x))
        return results
    for i in range(3):
        last = tick(i)
    cuda.synchronize()
    for g in groups:
        finite(g,6)
    startup = time.monotonic()-start
    # Save the pre-timing lane-zero metrics for a cross-mode replay check.
    # Each mode starts these three fits from exactly the same state and inputs.
    warm = [last[j][:,0].tolist() for j in range(3)]
    loops = SWEEPS*18//resident
    cuda.reset_peak_memory_stats()
    seconds = []
    with tempfile.TemporaryFile(mode='w+t') as telemetry:
        smi = subprocess.Popen(['nvidia-smi','--query-gpu=utilization.gpu,power.draw,clocks.sm,memory.used',
                                '--format=csv,noheader,nounits','-lms','500'],stdout=telemetry,stderr=subprocess.DEVNULL)
        try:
            for w in range(WINDOWS):
                cuda.synchronize()
                begin = time.monotonic()
                for i in range(loops):
                    last = tick(w*loops+i)
                cuda.synchronize()
                seconds.append(time.monotonic()-begin)
                if not all(torch.isfinite(t).all().item() for t in last):
                    raise RuntimeError('nonfinite metric')
        finally:
            smi.terminate()
            smi.wait(timeout=10)
        telemetry.seek(0)
        readings = []
        for line in telemetry:
            try:
                row = [float(v) for v in line.split(',')]
                if len(row)==4:
                    readings.append(row)
            except ValueError:
                pass
    allocated,reserved = cuda.max_memory_allocated(),cuda.max_memory_reserved()
    for g in groups:
        finite(g,6+WINDOWS*loops)
    samples = [SWEEPS*18/sec for sec in seconds]
    return dict(mode=name,seconds=seconds,updates_per_second=samples,median=median(samples),
                resident=resident,startup=startup,warm=warm,peak_allocated=allocated,peak_reserved=reserved,
                gpu_samples=len(readings),gpu_medians=[median(col) for col in zip(*readings)],
                updates_per_window=SWEEPS*18,verified_cursors=resident)


def main():
    plan = json.loads(Path('plan.json').read_bytes())
    if plan['study']!='s18zbench' or not 0<plan['deadline_epoch']-time.time()<=1800:
        raise ValueError('wrong benchmark plan')
    emit('loading')
    setup()
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!='Tesla T4':
        raise ValueError('wrong device')
    result = dict(plan=plan,status='review',step=0,device=torch.cuda.get_device_name(),
                  memory=torch.cuda.get_device_properties(0).total_memory,torch=str(torch.__version__),
                  cuda=torch.version.cuda,shapes=SHAPES,seeds=SEEDS,modes={})
    # Isolate graph/OOM failures in fresh processes. No checkpoints or real fits.
    for mode in ('parity',*MODES,'trio_repeat'):
        remaining = plan['deadline_epoch']-time.time()-455
        if remaining<60:
            result['stopped_before'] = mode
            break
        emit('pilot',mode=mode,remaining=remaining)
        try:
            p = subprocess.run([sys.executable,'-u',__file__,mode],capture_output=True,text=True,
                               timeout=min(remaining,215))
            if p.returncode:
                row = dict(error=p.stderr[-2400:],exit_code=p.returncode)
            else:
                row = json.loads(p.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            row = dict(error='mode time cap')
        result['modes'][mode] = row
        emit('pilot',mode=mode,result=row)
        result['step'] += 1
    ref = result['modes'].get('trio',{}).get('warm')
    if ref:
        for row in result['modes'].values():
            if 'warm' in row:
                row['warm_error'] = max(abs(a-b) for x,y in zip(ref,row['warm']) for a,b in zip(x,y))
    raw = json.dumps(result,allow_nan=False,sort_keys=True).encode()
    emit('done',size=len(raw),digest=hashlib.sha256(raw).hexdigest())
    sys.stdout.buffer.write(raw)
    sys.stdout.buffer.flush()


if __name__=='__main__':
    if len(sys.argv)==1:
        main()
    else:
        setup()
        with sdpa_kernel(SDPBackend.MATH):
            mode = sys.argv[1]
            if mode=='parity':
                output = {str(w):parity((w,d),SEEDS,'cuda') for w,d in SHAPES}
            else:
                output = run_mode('trio' if mode=='trio_repeat' else mode)
            print(json.dumps(output,allow_nan=False))
