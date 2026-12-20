"""17D independently optimized bilingual reader. No test execution in the GPU worker."""
import time
import sys
import run_s16b as cohort
import torch
import s17d_data as data
import s17d_model as model
import s17d_text as text
from s16b_prepare import digest


def transfer(data_dict, device):
    return {name:value.to(device=device,dtype=torch.long) for name,value in data_dict.items()}


def advance(fits, stream, start, end):
    gpu = stream['codes'].is_cuda
    if gpu:
        torch.cuda.synchronize()
    for step in range(start,end):
        batch = {k:v[step] for k,v in stream.items()}
        for f in fits:
            with torch.cuda.stream(f.stream):
                f.update(batch)
    if gpu:
        torch.cuda.synchronize()
    if not torch.isfinite(torch.stack([f.total for f in fits])).all():
        raise FloatingPointError('nonfinite loss or gradient')


@torch.no_grad()
def validate(modules, groups):
    scores = {}
    for name, x in groups.items():
        gold = x['codes'].tolist()
        routes = scores[name] = {}
        for src in data.LANGS:
            wire = modules['enc_'+src].encode(x['enc_'+src]).checked(32,256)
            logits = modules['core'](wire)
            if not torch.isfinite(logits).all():
                raise FloatingPointError('nonfinite predictions')
            answer = model.answer_wire(logits.argmax(1))
            for dst in data.LANGS:
                outputs = modules['dec_'+dst].decode(answer)
                exact = [not o.exhausted and o.text == text.answer(t,dst)
                         for t,o in zip(gold,outputs,strict=True)]
                routes[src+'->'+dst] = dict(total=len(exact),correct=sum(exact),
                    decisive=sum(a and b for a,b in zip(exact[::8],exact[2::8],strict=True)),
                    missing=sum(exact[4::8]),conflict=sum(exact[5::8]))
    return scores


def window(fits, stream, groups, start):
    began = time.monotonic()
    end = start + 100
    advance(fits,stream,start,end)
    training, validation = {}, {}
    for f in fits:
        if f.opt.state[next(f.model.parameters())]['step'].item() != end:
            raise ValueError('missed reader update')
        training[f.key] = (f.total / 100).tolist()
        f.total.zero_()
    if end % 500 == 0:
        modules = {f.key:f.model.eval() for f in fits}
        for i in range(3):
            validation[str(i)] = validate({m:modules[f'{i}-{m}'] for m in model.MODULES}, groups)
        for f in fits:
            f.model.train()
    return dict(step=end, training=training, validation=validation, elapsed=time.monotonic()-began)


def main():
    caps = {'s17d': 10800, 's17dr': 7200}
    study = sys.argv[1] if len(sys.argv) == 2 else 's17d'
    plan, hardware, pack, _ = cohort.setup(study, caps[study])
    m = pack['manifest']
    if (m['steps'] != data.STEPS or m['cutoffs'] or m['schema'] != cohort.sha(data.__file__)
            or m['renderer'] != cohort.sha(text.__file__) or m['splits'] != digest(data.panels())):
        raise ValueError('wrong study stream')
    train = transfer(pack['train'],'cuda')
    groups = {k:transfer(v,'cuda') for k,v in pack['validation'].items()}
    fits = [model.Fit(i,name) for i in range(3) for name in model.MODULES]
    cohort.status('pilot',hardware=hardware)
    dummy = {k:torch.ones_like(v[:1]) for k,v in train.items()}
    dummy['fields'][:,:,3,2] = -1
    state, perf = cohort.replay_pilot(fits, lambda fs:advance(fs,dummy,0,1))
    cohort.run_cohort(plan,hardware,m,{}, {},fits,state,perf,100,lambda step:step%500==0,
                      lambda step,matched,cutoffs:window(fits,train,groups,step))


if __name__=='__main__':
    cohort.entrypoint(main)
