from pathlib import Path
import pytest

pytestmark = pytest.mark.acceptance

torch = pytest.importorskip('torch')


def test_joint_pilot_and_matched_boundary(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import run_s17a as w
    from s17a_prepare import inputs
    from s17a_train import output_tokens
    anchor = w.cohort.BankedAnchor(w.cohort.resolve('latent-core-research')).requires_grad_(False).eval()
    core = w.make_core(256, 0, 'cpu')[0].requires_grad_(False).eval()
    sample = inputs({'en':['route e0','route e1'], 'es':['ruta e0','ruta e1']})
    fields = torch.zeros(2,32,6,dtype=torch.long)
    fields[:,0] = 1
    panel = dict(gold=['e0','e1'], fields=fields, **{c:sample for c in w.CONDITIONS})
    fits = [w.Fit(0, m, 'limited', 'cpu') for m in w.MODULES]
    targets = output_tokens([('en','e0'),('es','e1')]*2)
    train = dict(fields=fields.repeat(2,1,1,1),targets=targets.repeat(2,1,1),
                 limited={k:x.repeat(2,1,1) for k,x in sample.items()})
    anchors = {13100:anchor}
    w.cohort.replay_pilot(fits, lambda fs: w.advance(fs,anchors,train,0,1))
    monkeypatch.setattr(w, 'INTERVAL', 2)
    matched = {}
    row = w.window(fits, anchors, {13100:core}, train, panel, 0, matched,
                   {m:{'limited':1 if m=='control' else 2} for m in w.MODULES})
    assert matched.keys() == row['training'].keys()
    for f in fits:
        scores = w.validate(f, anchor, core, panel)
        assert scores['full']['pairs'] == (4 if f.lang=='control' else 1)
        same = all(torch.equal(matched[f.key][k],t) for k,t in f.model.state_dict().items())
        assert same == (f.lang != 'control')
