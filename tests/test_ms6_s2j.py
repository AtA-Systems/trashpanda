import json
from collections import Counter

import pytest

torch = pytest.importorskip("torch")
from scripts import ms6_s2j as j

pytestmark = pytest.mark.unit


def test_contrasts():
    rows = list(j.panel())
    assert Counter(r[0] for r in rows) == dict(
        zip(j.SPLITS, [1536, 384, 384, 384, 256, 192], strict=True)
    )
    assert len({x for i in range(120) for x in j.names(i)}) == 240
    assert not {r[2] for r in rows[:1536]} & {r[2] for r in rows[1536:]}
    assert not {r[3] for r in rows[:1536]} & {r[3] for r in rows[1536:]}
    for split in j.SPLITS[:4]:
        group = [r for r in rows if r[0] == split]
        for k in range(0, len(group), 16):
            family = group[k : k + 16]
            assert (
                len(
                    {
                        tuple(sorted(word.rstrip(".,") for word in r[2].split()))
                        for r in family
                    }
                )
                == 1
            )
            for field in [2, 3]:
                assert len({r[field] for r in family}) == 4
                assert set(
                    Counter((r[field], r[4] is None) for r in family).values()
                ) == {2}
            for _, i, d, q, g in family:
                if g:
                    assert g in d
                if split == "roles":
                    who = next(x for x in j.names(i) if x in q)
                    assert d.count(who) == 2
                    assert (g is not None) == (
                        f"To {who}," in d
                        if "number of" in q
                        else f"{who} registered" in d
                    )


def test_threshold_and_scoring():
    assert j.threshold([1, 2, 2, 3], [False, True, False, True]) == 2
    rows = list(j.panel())
    pred = [[r[4] or r[2].split()[0], 0] for r in rows]
    m = j.counts(rows, pred, [1 if r[4] else -1 for r in rows])
    assert m["roles"] == [384, 192, 192, 192, 192, 0, 24]
    assert m["values"] == [192, 0, 192, 192, 0, 0, 32]
    assert j.counts(rows, pred, [1] * len(rows))["names"][-1] == 0


def test_only_permitted_inputs():
    h = torch.randn(2, 6, 768)
    q = torch.randn(2, 1536)
    args = (
        torch.ones(2, 6, dtype=torch.bool),
        q,
        torch.tensor([1, 1]),
        torch.tensor([2, 2]),
    )
    for arm in j.ARMS:
        net = j.Verifier(arm)
        a = net(h, *args)
        a.sum().backward()
        changed = h.clone()
        if arm == "masked":
            changed[:, 1:3] += 4
        elif arm == "span":
            changed[:, 4:] += 4
        torch.testing.assert_close(a, net(changed, *args))


def test_receipt():
    if not j.REPORT.exists():
        pytest.skip("pre-score")
    data = json.loads(j.REPORT.read_bytes())
    j.verify(data)
    for arm in data["models"].values():
        if "logits" not in arm:
            continue
        assert len(arm["losses"]) == 20
        for split in j.SPLITS:
            n, neg, exact, retain, reject, wrong, complete = arm["counts"][split]
            assert retain <= exact <= n - neg and reject <= neg and wrong + retain <= n
            assert complete * (6 if split == "values" else 16) <= retain + reject
