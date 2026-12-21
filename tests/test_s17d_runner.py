from pathlib import Path
import pytest

pytestmark = pytest.mark.acceptance

torch = pytest.importorskip('torch')


def test_reader_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_s17d as r
    from s17d_prepare import encode
    fits = [r.model.Fit(0,m,'cpu') for m in r.model.MODULES]
    batch = encode(r.data.batch(0))
    stream = {k:x.unsqueeze(0) for k,x in batch.items()}
    r.cohort.replay_pilot(fits,lambda fs:r.advance(fs,stream,0,1))
    assert all(not f.opt.state for f in fits)
    r.advance(fits,stream,0,1)
    states = [f.snapshot() for f in fits]
    r.advance(fits,stream,0,1)
    expected = [r.cohort.on_cpu(f.model) for f in fits]
    for f,s in zip(fits,states):
        f.restore(s)
    r.advance(fits,stream,0,1)
    for f,s in zip(fits,expected):
        torch.testing.assert_close(f.model.state_dict(),s,rtol=0,atol=0)
    panel = encode(r.data.panels()['val']['common'][0])
    scores = r.validate({f.module:f.model.eval() for f in fits},{'sample':panel})['sample']
    assert len(scores)==4 and all(x['total']==8 for x in scores.values())
