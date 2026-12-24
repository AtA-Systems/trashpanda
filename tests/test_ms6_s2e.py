import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from scripts import ms6_s2e as s

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("lang", s.LANGS)
def test_splits_and_changes(lang):
    rows = list(s.panel(lang))
    n = s.FIT * len(s.TASKS) * 10
    assert len(rows) == 2800
    for j in (0, 1, 2):
        assert not {r[j] for r in rows[:n]} & {r[j] for r in rows[n:]}
    for i in range(0, len(rows), 10):
        group = rows[i : i + 10]
        labels = [r[-1] for r in group]
        a, b = labels[:2]
        assert {a, b} == {0, 1} and labels == [a, b, b, a, a, b, 2, b, a, 2]
        assert len({r[0] for r in group}) == 5
        for j in range(2):
            assert len({r[1] for r in group[j::2]}) == 1
        for text, _, opts, y in group:
            if y != 2:
                assert opts[y] in text
    gold = s.labels(lang)
    stats = s.metrics(gold, gold)
    assert (
        stats["contrast"] == [16] * 5
        and stats["abstain"] == [32] * 5
        and stats["complete"] == [16] * 5
    )
    assert s.metrics("2" * 800, gold)["items"] == [32] * 5


def test_candidate_equivariance_and_padding():
    torch.manual_seed(2)
    net = s.Receiver(12)
    h = torch.randn(3, 7, 12)
    mask = torch.ones(3, 7, dtype=torch.bool)
    mask[:, -1] = False
    q = torch.randn(3, 12)
    opts = torch.randn(3, 2, 12)
    x = net(h, mask, q, opts)
    h = h.clone()
    h[:, -1] = 99
    torch.testing.assert_close(x, net(h, mask, q, opts.flip(1))[:, [1, 0, 2]])
    assert x[:, -1].eq(0).all()
    torch.nn.functional.cross_entropy(x, torch.tensor([0, 1, 2])).backward()


def test_shuffle_and_controls():
    rows = torch.arange(100).reshape(20, 5)
    mix = s.scrambled(rows, 101)
    assert torch.equal(rows[:, 1:], mix[:, 1:]) and not torch.equal(rows, mix)
    assert torch.equal(rows[:, 0].view(-1, 10), mix[:, 0].view(-1, 10).sort(1).values)
    mask = torch.tensor([[True, True, False]])
    h = torch.tensor([[[1.0, 0], [0.0, 1], [0.0, 0]]])
    args = (h, mask, torch.ones(2, 2), rows)
    assert s.prepare(args, "question", torch.ones(2))[0].eq(0).all()
    torch.testing.assert_close(
        s.prepare(args, "mean", torch.zeros(2))[0], torch.ones(1, 1, 2)
    )


def test_published_predictions():
    p = Path(s.PINS).with_name("COG-EXP-020S2E.json")
    if not p.exists():
        pytest.skip("pre-score freeze")
    d = json.loads(p.read_bytes())
    assert len(d["fits"]) == 18
    assert {(r["fit"], r["arm"], r["seed"]) for r in d["fits"]} == {
        (lang, a, n) for lang in s.LANGS for a in s.ARMS for n in s.SEEDS
    }
    for lang in s.LANGS:
        m = d["cache"][lang]
        assert m["panel"] == s.panel_hash(lang)
        assert (
            s.metrics(s.native_labels(lang, m["native"]), s.labels(lang))
            == m["metrics"]
        )
    for fit in d["fits"]:
        for lang, result in fit["scores"].items():
            assert s.metrics(result["pred"], s.labels(lang)) == result["metrics"]
            assert len(result.get("shuffle", [])) == (
                0 if fit["arm"] == "question" else 10
            )
