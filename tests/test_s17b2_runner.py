from pathlib import Path
import pytest

pytestmark = pytest.mark.acceptance

torch = pytest.importorskip('torch')


def test_paired_training_and_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_s17b2 as w
    fits = [w.make_fit(1, 'es', a, 'cpu') for a in w.data.ARMS]
    banks = {a:w.bank([('literal', n)],'cpu') for a,n in zip(w.data.ARMS, ('Abcd','Abcdefghijklm'))}
    ids = torch.zeros((1,32), dtype=torch.long)
    w.cohort.replay_pilot(fits, lambda fs:w.advance(fs, banks, ids))
    assert fits[0].key != fits[1].key
    torch.testing.assert_close(fits[0].model.state_dict(),fits[1].model.state_dict(),rtol=0,atol=0)
    w.advance(fits, banks, ids)
    assert fits[0].total[0] != fits[1].total[0]
    with pytest.raises(ValueError):
        fits[0].restore(fits[1].snapshot())
