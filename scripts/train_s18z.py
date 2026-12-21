"""18Z concurrent reader fits; the training archive contains no locked readout."""
import gc
import json
import math
import os
from pathlib import Path
import time

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from scripts.bench_s18z import Direct, dummy, setup, COUNTS
from scripts.s18z_graph import Fit, SHAPES
from scripts.s18z_check import Stopper, choose, validate
from scripts.train_s18x import LANGS, NAMES, SEEDS, weights

CAP = 28800
RATES = (.0001,.0003,.0006)
BASE = 15000
LIMIT = 60000
MARGIN = 720


def costs():
    x = dummy(445,'cpu')
    result = {}
    for (shape,spec),n in zip(SHAPES.items(),COUNTS,strict=True):
        m = Direct(*spec,18001)
        if sum(p.numel() for p in m.parameters())!=n:
            raise ValueError('parameter mismatch')
        with sdpa_kernel(SDPBackend.MATH),FlopCounterMode(display=False) as counter:
            m(x).backward()
        result[shape] = counter.get_total_flops()
    return result


def cuts(flops):
    return {k:30000*min(flops.values())//v for k,v in flops.items()}


def specs(tuning,rates):
    for shape in SHAPES:
        for lang in LANGS:
            for i in range(3):
                seed = 18901 if tuning else SEEDS[i]
                key = f'{i if tuning else seed}-{lang}-{shape}'
                yield key,lang,shape,seed+100*(lang=='es'),RATES[i] if tuning else rates[shape]


def unpack(data):
    return tuple(tuple(data[s+'_'+k] for k in NAMES) for s in 'pq')


def convert(batch):
    return tuple(tuple(x.float() if i==2 else x.long() for i,x in enumerate(side)) for side in batch)


def train_views(data):
    return {lang:tuple(tuple(t.to('cuda') for t in side) for side in unpack(data[lang])) for lang in LANGS}


def batch_at(data,i):
    return {lang:convert(tuple(tuple(t[i%len(t)] for t in side) for side in pair)) for lang,pair in data.items()}


def fake_data():
    data = {}
    for j,lang in enumerate(LANGS):
        batches = [dummy(890+j*10+i,'cpu') for i in range(4)]
        data[lang] = tuple(tuple(torch.stack(t).short().cuda() for t in zip(*s)) for s in zip(*batches))
    return data


def fake_panel():
    data = {}
    for side, length, events in [('p',160,7),('q',64,1)]:
        for k,shape in zip(NAMES,[(length,),(length,8),(length,),(events,8),(events,8)],strict=True):
            data[side+'_'+k] = torch.full((1280,*shape),1 if k=='starts' else 5,device='cuda',
                                          dtype=torch.float if k=='starts' else torch.long)
    keys = [(str(i//128),i%32,('FS','US','FH','UH')[(i//32)%4],'bag') for i in range(640)]
    return dict(data=data,keys=keys)


def tick(active,data,i):
    batch = batch_at(data,i)
    for key,fit in active.items():
        fit.tick(batch[key.split('-')[1]])
    for fit in active.values():
        fit.join()


def gate(tick_seconds,check_seconds,save_seconds,save_bytes,terminal_seconds,terminal_bytes):
    # One full-size pilot generation includes independent restore. Bound rolling
    # payloads plus stops and immutable snapshots by their actual byte volume.
    if (min(tick_seconds,check_seconds,save_seconds,save_bytes,terminal_seconds,terminal_bytes)<=0
            or save_bytes<=terminal_bytes):
        raise ValueError('invalid timing data')
    compute = 65000*tick_seconds + 63*check_seconds
    # Fit an affine transfer time from a full rolling-sized generation and a
    # restored small archive. At most 7 pre-selection saves, 19 full saves,
    # 5 fixed/work and 18 stop archives. Include an extra rolling slot.
    slope = max(0.,(save_seconds-terminal_seconds)/(save_bytes-terminal_bytes))
    fixed = max(0.,terminal_seconds-slope*terminal_bytes)
    payload = (7*310 + 19*410 + 4*102 + 410)*1024**2
    operations = 49*fixed+slope*payload+MARGIN+180
    return dict(tick_seconds=tick_seconds,check_seconds=check_seconds,save_seconds=save_seconds,
                save_bytes=save_bytes,terminal_seconds=terminal_seconds,terminal_bytes=terminal_bytes,
                projected=compute,operations=operations,required=1.35*compute+operations)


def check_replay(fit,x):
    before = fit.state()
    fit.halve()
    fit.tick(x)
    first = fit.flush()
    other = Fit.restore(before)
    other.halve()
    other.tick(x)
    second = other.flush()
    if first!=second:
        raise ValueError('metric replay mismatch')
    a,b = fit.state(),other.state()
    for key,t in a['model'].items():
        if not torch.equal(t,b['model'][key]):
            raise ValueError('model replay mismatch')
    for i,st in a['optim']['state'].items():
        for k,t in st.items():
            if not torch.equal(t,b['optim']['state'][i][k]):
                raise ValueError('Adam replay mismatch')
    return before


def lr_check(fit,data):
    # Continue on disposable data through the true warmup boundary. Compare
    # the graph against a separately stepped AdamW with explicit per-step LR.
    while fit.step<498:
        fit.tick(batch_at(data,fit.step)['en'])
    fit.flush()
    before = fit.state()
    model = Direct(*SHAPES[fit.shape],fit.seed).cuda()
    model.load_state_dict(before['model'])
    opt = torch.optim.AdamW(model.parameters(),foreach=False,capturable=True)
    opt.load_state_dict(before['optim'])
    for n in (499,500,501):
        if n==501:
            fit.halve()
        x = batch_at(data,n)['en']
        fit.tick(x)
        fit.flush()
        expected = fit.peak*min(n/500,1.)*(.5 if n==501 else 1.)
        if not math.isclose(fit._lr.item(),expected,rel_tol=2e-6):
            raise ValueError('captured LR mismatch')
        opt.param_groups[0]['lr'] = fit._lr.detach().clone()
        opt.zero_grad(set_to_none=True)
        model(x).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False)
        opt.step()
        for a,b in zip(model.parameters(),fit.model.parameters(),strict=True):
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)


def pilot(saves,cohort,train):
    # Reserve exactly the future resident training tensor volume; no real
    # examples enter the pilot. Also reserve space for the second language.
    reserved = [torch.empty_like(t,device='cuda') for stream in train.values() for t in stream.values()]
    extra = fake_panel()
    data = fake_data()
    panel = fake_panel()
    active = {k:Fit(shape,seed,peak) for k,lang,shape,seed,peak in specs(True,{})}
    for i in range(5):
        tick(active,data,i)
    for fit in active.values():
        fit.flush()
    windows = []
    for j in range(3):
        torch.cuda.synchronize()
        start = time.monotonic()
        for i in range(36):
            tick(active,data,i)
        for fit in active.values():
            fit.flush()
        windows.append((time.monotonic()-start)/36)
    cohort.status('pilot',windows=windows)
    # All 18 checks on the larger panel, after a disposable warm-up.
    validate(next(iter(active.values())).model,panel)
    torch.cuda.synchronize()
    start = time.monotonic()
    for fit in active.values():
        result = validate(fit.model,panel)
        if not math.isfinite(result['loss']):
            raise ValueError('pilot check')
    check_seconds = time.monotonic()-start
    state = {k:f.state() for k,f in active.items()}
    for shape in SHAPES:
        check_replay(active['0-en-'+shape],batch_at(data,2)['en'])
    # Simulate a stop: advance only survivors, and verify the removed cursor.
    stopped = active.pop('0-en-S')
    frozen = stopped.state()
    tick(active,data,0)
    for fit in active.values():
        fit.flush()
    if stopped.step!=114 or any(f.step!=(115 if k in ('0-en-W','0-en-D') else 114) for k,f in active.items()):
        raise ValueError('stop isolation')
    after = stopped.state()
    torch.testing.assert_close(after['model'],frozen['model'],rtol=0,atol=0)
    torch.testing.assert_close(after['optim']['state'],frozen['optim']['state'],rtol=0,atol=0)
    for shape in SHAPES:
        lr_check(active['1-en-'+shape],data)
    cohort.status('pilot',validation=check_seconds,replay=True,peak=torch.cuda.max_memory_allocated())
    full = {k:dict(fit=v,best=weights((stopped if k=='0-en-S' else active[k]).model)) for k,v in state.items()}
    full['meta'] = torch.zeros(3*1024**2,dtype=torch.uint8)
    saves.save(0,full.items(),kind='pilot')
    save = saves.log[-1]
    if save['bytes']>420*1024**2:
        raise ValueError('rolling storage overflow')
    saves.save(0,[('timing',full['0-en-W'])],kind='terminal')
    small = saves.log[-1]
    del reserved,extra
    return dict(gate(max(windows),check_seconds,save['seconds'],save['bytes'],small['seconds'],small['bytes']),windows=windows)


def cuda_checks(pack,split):
    result = {}
    for lang in LANGS:
        panel = pack['checks'][lang][split]
        result[lang] = dict(keys=panel['keys'],data={k:x.to('cuda',dtype=torch.float32 if k.endswith('_starts')
                            else torch.long) for k,x in panel['data'].items()})
    return result


def endpoints(tuning,work):
    end = 5000 if tuning else LIMIT
    return sorted(set(range(250,end+1,250)) | (set() if tuning else set(work.values())))


def pick(history, failed):
    choices = {}
    for shape in SHAPES:
        rows = {rate:[] for rate in RATES}
        for window in history:
            for k,r in window.get('checks',{}).items():
                if k not in failed and k.endswith('-'+shape):
                    rows[RATES[int(k[0])]].append(r)
        choices[shape] = choose(rows)
    return choices


def guard(plan):
    if time.time()+MARGIN>=plan['deadline_epoch']:
        raise TimeoutError('release reserve')


def phase(tuning,rates,pack,data,work,saves,cohort,plan,perf=None):
    label = 'rate' if tuning else 'monitor'
    panels = cuda_checks(pack,label)
    active = {k:Fit(shape,seed,peak) for k,lang,shape,seed,peak in specs(tuning,rates)}
    stoppers = {k:Stopper() for k in active}
    history, failed, archived, stopped, best = [], {}, [], {}, {}
    first = 0
    def save(kind,step,items,tag):
        guard(plan)
        saves.save(step,items,kind=kind)
        archived.append(dict(generation=saves.generation,step=step,tag=tag))
        cohort.status('training',phase=label,step=step,durable=saves.generation,tag=tag)
    for end in endpoints(tuning,work):
        guard(plan)
        start = time.monotonic()
        for i in range(first,end):
            tick(active,data,i)
        window = dict(step=end,metrics={})
        for k in list(active):
            try:
                window['metrics'][k] = active[k].flush()
            except FloatingPointError:
                failed[k] = end
                del active[k]
                best.pop(k,None)
        window['seconds'] = time.monotonic()-start
        history.append(window)
        first = end
        if not active:
            raise RuntimeError('no healthy fits')
        cohort.status('training',phase=label,step=end,members=len(active),seconds=window['seconds'],failed=failed)
        closing = {}
        if end%1000==0 and (not tuning or end>=3000):
            start = time.monotonic()
            checks = window['checks'] = {}
            for k,f in list(active.items()):
                r = validate(f.model,panels[k.split('-')[1]])
                if not all(math.isfinite(r[name]) for name in ('loss','nll','score','familiar','joint')):
                    failed[k] = end
                    del active[k]
                    best.pop(k,None)
                    continue
                checks[k] = r
                if not tuning:
                    stop = stoppers[k]
                    decision = stop.update(end,r['score'],r['nll'])
                    if decision['best']:
                        best[k] = weights(f.model)
                    if decision['halve']:
                        f.halve()
                    if decision['stop']:
                        stopped[k] = dict(step=end,reason=decision['stop'],selection=vars(stop))
                        closing[k] = dict(final=f.state(),selected=best[k],receipt=stopped[k])
            window['validation_seconds'] = time.monotonic()-start
        if not tuning:
            fixed = {k:dict(model=weights(f.model)) for k,f in active.items()
                     if end in (5000,15000,30000) or work[f.shape]==end}
            if fixed:
                save('terminal',end,fixed.items(),'snapshot')
                del fixed
            if closing:
                save('terminal',end,closing.items(),'stop')
                for k in closing:
                    del active[k],best[k]
                closing.clear()
        if end%2500==0 and active:
            def items():
                yield 'meta',dict(phase=label,rates=rates,history=history,failed=failed,stopped=stopped,
                                  archives=archived,torch_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state())
                for key,fit in active.items():
                    yield key,dict(fit=fit.state(),best=best.get(key),stopper=vars(stoppers[key]))
            save('training',end,items(),'rolling')
            if perf:
                done = end if tuning else 5000+end
                measured = sum(w['seconds'] for w in history)/end
                checks_left = 60+(5000-end)//1000 if tuning else 60-end//1000
                remaining = (65000-done)*measured+checks_left*perf['check_seconds']
                remaining += MARGIN+(perf['operations']-MARGIN)*(65000-done)/65000
                if time.time()+remaining>=plan['deadline_epoch']:
                    raise TimeoutError('remaining work exceeds allocation')
        if not active:
            break
    if not tuning and (failed or len(stopped)!=18):
        raise RuntimeError('incomplete main cohort')
    return dict(history=history,failed=failed,archives=archived,stopped=stopped)


def main():
    import run_s16b as cohort
    setup()
    cohort.status('loading')
    plan = json.loads(Path('plan.json').read_bytes())
    if (plan['study']!='s18z' or not MARGIN<plan['deadline_epoch']-time.time()<=CAP or
            plan.get('base_generation')!=0 or Path('resume.json').exists() or
            cohort.sha('prepared.pt')!=plan['prepared_sha256'] or cohort.sha('parents.pt')!=plan['parents_sha256'] or
            torch.load('parents.pt',weights_only=True,map_location='cpu')!={}):
        raise ValueError('wrong inputs or deadline')
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!='Tesla T4':
        raise ValueError('expected one T4')
    hardware = dict(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=str(torch.__version__),
                    memory=torch.cuda.get_device_properties(0).total_memory)
    pack = torch.load('prepared.pt',weights_only=True,map_location='cpu',mmap=True)
    manifest = pack['manifest']
    if manifest['study']!='s18z' or manifest['flops']!=costs() or manifest['steps']!=BASE:
        raise ValueError('manifest or operator count mismatch')
    work = cuts(manifest['flops'])
    saves = cohort.Saves(plan)
    cohort.status('pilot',hardware=hardware,work=work)
    perf = pilot(saves,cohort,pack['train'])
    gc.collect()
    torch.cuda.empty_cache()
    remaining = plan['deadline_epoch']-time.time()
    cohort.status('pilot',perf=perf,remaining=remaining)
    if perf['required']>=remaining:
        raise TimeoutError('worst case exceeds cap; no training')
    data = train_views(pack['train'])
    tuning = phase(True,None,pack,data,work,saves,cohort,plan,perf)
    rates = pick(tuning['history'],tuning['failed'])
    cohort.status('training',phase='rates frozen',rates=rates)
    gc.collect()
    torch.cuda.empty_cache()
    fits = phase(False,rates,pack,data,work,saves,cohort,plan,perf)
    report = dict(plan=plan,status='review',step=max(v['step'] for v in fits['stopped'].values()),
                  hardware=hardware,pilot=perf,manifest=manifest,work=work,checks=tuning,rates=rates,
                  fits=fits,checkpoints=saves.log,allocated=torch.cuda.max_memory_allocated(),
                  reserved=torch.cuda.max_memory_reserved())
    cohort.dump('result.json',report)
    cohort.status('done',digest=cohort.sha('result.json'),size=Path('result.json').stat().st_size)


if __name__=='__main__':
    import run_s16b
    with sdpa_kernel(SDPBackend.MATH):
        run_s16b.entrypoint(main)
