import json

import pytest

torch = pytest.importorskip("torch")
from scripts import ms6_s2f as f

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("lang", f.e.LANGS)
def test_inventory(lang):
    extra, ids, ix = f.inventory(lang)
    assert len(extra) == 64 and len(ids) == 660 and len(ix) == 800
    for task in f.e.TASKS:
        for i in range(f.e.FIT):
            assert f.familiar(lang, task, i) == f.e.questions(lang, task, i)
    for j, (p, q, opts, y) in enumerate(list(f.e.panel(lang))[f.N :]):
        other = list(ids)[ix[j]]
        assert q != other
        if j >= 480:
            name = f.e.nonce(2 * (40 + j % 160 // 10) + j % 2)
            assert name in other and name in q
    stats = f.score(f.e.labels(lang), lang, "new")
    assert list(stats.values()) == [[160, 16, 0, 32, 32, 48]] * 5


def test_bias_switch():
    net = f.Diagnostic(12)
    base = f.e.Receiver(12)
    base.load_state_dict(net.state_dict())
    inputs = (
        torch.randn(5, 4, 12),
        torch.ones(5, 4, dtype=torch.bool),
        torch.randn(5, 12),
        torch.randn(5, 2, 12),
    )
    ref = base(*inputs)
    assert torch.equal(ref, net(*inputs))
    net.biased = False
    assert not torch.equal(ref, net(*inputs))


def test_receipt():
    p = f.PARENT.with_name("COG-EXP-020S2F.json")
    if not p.exists():
        pytest.skip("pre-score")
    r = json.loads(p.read_bytes())
    f.check(r)
    assert 0 < r["end"] - r["start"] < 1800
    for lang in f.e.LANGS:
        for key in ("baseline", "unbiased"):
            stats = f.score(r[lang][key]["pred"]["new"], lang, "new")
            old = f.e.metrics(r[lang][key]["pred"]["new"], f.e.labels(lang))
            assert old["contrast"] == [v[1] for v in stats.values()]
