import json

import pytest

torch = pytest.importorskip("torch")
from scripts import ms6_s2g as g

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("lang", g.e.LANGS)
def test_targets(lang):
    fit, fn = g.strings(lang, "fit")
    fam, n = g.strings(lang, "familiar")
    new, nn = g.strings(lang, "new")
    assert len(set(fit)) == 160 and len(set(new)) == len(set(fam)) == 64
    assert n == nn and not set(n) & set(fn) and len(set(fit + fam + new)) == 288
    assert fam == g.f.inventory(lang)[0]


def test_ranking_and_padding():
    a, b = torch.eye(2).split(1)
    x = torch.cat([a, a])
    ns = g.pack([a, b], False, 0)
    qs = g.pack([x, b, x, b], True, 0)
    ref = g.scores((qs, ns), torch.nn.Identity())
    assert g.metrics(g.summarize(ref)) == [4, 4, 2, 1.0]
    assert g.metrics(g.summarize(ref * 0)) == [0, 0, 0, 0.5]
    qs[0][1, 1] = a
    torch.testing.assert_close(g.scores((qs, ns), torch.nn.Identity()), ref)
    assert g.diagnostic(([x, b, x, b], [a, b])) == pytest.approx([1.0, 1.0])


def test_receipt():
    if not g.RECEIPT.exists():
        pytest.skip("pre-score")
    data = json.loads(g.RECEIPT.read_bytes())
    g.check(data)
    for lang in g.e.LANGS:
        for arm in data[lang]["arms"].values():
            for r in arm["results"].values():
                assert all(
                    m > 0 or k > 1 for k, m in zip(r["rank"], r["margin"], strict=True)
                )
