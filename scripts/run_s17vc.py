"""Grounded synthetic vocabulary pilot, keeping all three parent cores frozen."""
import time
import torch
import run_s16b as cohort
from run_s17a import tensors, advance
from s16_core import make_core, run_core
from s16b_eval import _predict
from s16b_prepare import digest
from trashpanda.cognition.tasks import ANSWERS
import s17vc_data as data
import s17vc_text as text


def make_fit(i, lang, arm, device):
    if arm not in data.ARMS:
        raise ValueError('invalid 17VC condition')
    fit = cohort.Fit(cohort.PARENTS[i], lang, 128, cohort.Tokenizer(text.vocab(lang)), device)
    fit.arm, fit.key = arm, f'{i}-{lang}-{arm}'
    return fit


@torch.no_grad()
def validate(fit, anchor, core, groups):
    scores = {}
    for name, panel in groups.items():
        x, diagnostic = _predict(fit.model, panel['tokens'][fit.lang], anchor.inputs(panel['fields']))
        logits = anchor.classify(run_core(core, x)[0])
        if not torch.isfinite(logits).all():
            raise FloatingPointError('nonfinite anchor')
        hits = [ANSWERS[i] == t for i,t in zip(logits.argmax(-1).tolist(), panel['gold'], strict=True)]
        scores[name] = dict(worlds=len(hits)//4, paired=
                            sum(a and b for a,b in zip(hits[::4],hits[1::4],strict=True)),
                            decisive=sum(a and b for a,b in zip(hits[::4],hits[2::4],strict=True)),
                            **diagnostic)
    return scores


def window(fits, anchors, cores, train, groups, start):
    began = time.monotonic()
    end = start + 100
    advance(fits, anchors, train, start, end)
    training, validation = {}, {}
    for f in fits:
        if f.opt.state[next(f.model.parameters())]['step'].item() != end:
            raise ValueError('missed encoder update')
        training[f.key] = (f.total / 100).tolist()
        f.total.zero_()
        if end % 500 == 0:
            f.model.eval()
            validation[f.key] = validate(f, anchors[f.parent], cores[f.parent], groups)
            f.model.train()
    return dict(step=end, training=training, validation=validation, elapsed=time.monotonic()-began)


def main():
    plan, hardware, pack, parents = cohort.setup('s17vc', 7200)
    m = pack['manifest']
    if (m['steps'] != data.STEPS or m['cutoffs'] or m['generator'] != cohort.sha(data.__file__)
            or m['renderer'] != cohort.sha(text.__file__) or m['splits'] != digest(data.panels())):
        raise ValueError('unexpected 17VC stream')
    train, validation = tensors(pack['train'], 'cuda'), tensors(pack['validation'], 'cuda')
    anchors, cores = {}, {}
    for p in cohort.PARENTS:
        anchor = cohort.BankedAnchor(cohort.resolve('latent-core-research'))
        anchor.load_state_dict(parents[p]['anchor'])
        anchors[p] = anchor.requires_grad_(False).eval().cuda()
        core = make_core(256, 0, 'cuda')[0]
        core.load_state_dict(parents[p]['core'])
        cores[p] = core.requires_grad_(False).eval()
    fits = [make_fit(i,l,a,'cuda') for i in range(3) for l in data.LANGS for a in data.ARMS]
    if any(f.model.tokenizer.identity != m['tokenizers'][f.lang] for f in fits):
        raise ValueError('encoder vocabulary mismatch')
    cohort.status('pilot', hardware=hardware)
    dummy = {a:{l:torch.ones_like(x[:1]) for l,x in train[a].items()} for a in data.ARMS}
    dummy['fields'] = torch.ones_like(train['fields'][:1])
    dummy['fields'][:,:,16:] = 0
    state, perf = cohort.replay_pilot(fits, lambda fs:advance(fs,anchors,dummy,0,1))
    cohort.run_cohort(plan, hardware, m, parents, anchors, fits, state, perf, 100,
                      lambda step: step % 500 == 0,
                      lambda step, matched, cutoffs: window(fits,anchors,cores,train,validation,step))


if __name__ == '__main__':
    cohort.entrypoint(main)
