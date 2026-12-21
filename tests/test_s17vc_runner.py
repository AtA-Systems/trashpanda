from pathlib import Path
import pytest

pytestmark = pytest.mark.acceptance

torch = pytest.importorskip('torch')


def test_grounded_stream_pair(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_s17vc as w
    from s17vc_prepare import targets, encode
    from trashpanda.cognition.tasks import execute
    a = w.cohort.BankedAnchor(w.cohort.resolve('latent-core-research')).requires_grad_(False).eval()
    core = w.make_core(256, 0, 'cpu')[0].requires_grad_(False).eval()
    fits = [w.make_fit(0,'es',arm,'cpu') for arm in w.data.ARMS]
    batch = {}
    for fit in fits:
        rows = w.data.batch(0,fit.arm)
        batch[fit.arm] = {'es':encode(rows,'es',fit.model.tokenizer).unsqueeze(0).long()}
        fields = targets(rows).long().unsqueeze(0)
        assert torch.equal(batch.setdefault('fields',fields),fields)
    w.cohort.replay_pilot(fits,lambda fs:w.advance(fs,{13100:a},batch,0,1))
    torch.testing.assert_close(fits[0].model.state_dict(),fits[1].model.state_dict(),atol=0,rtol=0)
    w.advance(fits,{13100:a},batch,0,1)
    assert fits[0].total[0] != fits[1].total[0]
    panel = w.data.panels()['val']['common'][0]
    group = dict(fields=targets(panel).long(), gold=[execute(w.data.task(r))[0] for r in panel],
                 tokens={'es':encode(panel,'es',fits[0].model.tokenizer).long()})
    scores = w.validate(fits[0],a,core,{'fixture':group})['fixture']
    assert scores['worlds'] == 1 and 0 <= scores['paired'] <= 1
