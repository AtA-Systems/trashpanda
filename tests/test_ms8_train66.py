import io
import random

import pytest

torch = pytest.importorskip("torch")
from scripts import ms8_train66 as t

COUNTS = [
    1644,
    1935,
    15340,
    1516,
    2015,
    15279,
    1383,
    1786,
    12549,
    1315,
    1633,
    10755,
    1322,
    1610,
    10241,
    1092,
    1412,
    10870,
    1346,
    1583,
    9717,
    1436,
    1583,
    9516,
    1693,
    1824,
    11317,
    1864,
    1889,
    11298,
    1757,
    1805,
    11844,
    1718,
    1678,
    11375,
    1795,
    1694,
    11077,
    1758,
    1528,
    9687,
    1624,
    1545,
    8175,
    1431,
    1391,
    7514,
    1237,
    1186,
    5320,
    978,
    984,
    4948,
    945,
    991,
    4271,
    922,
    821,
    3871,
    850,
    807,
    3420,
    841,
    833,
    3394,
    834,
    793,
    2878,
    753,
    691,
    3075,
]


def test_allocation():
    rng = random.getstate()
    ids = t.sample(COUNTS)
    assert random.getstate() == rng
    assert t.base.editor_spec(ids)[1] == t.RANDOM_MASK
    assert [s[0] for s in t.layout(ids).values()] == COUNTS
    with pytest.raises(ValueError):
        t.sample(COUNTS[:-1])


def test_arms():
    a, b, c, d = (
        t.base.plan(),
        *(t.plan(x) for x in t.ARMS),
    )
    assert a["selection"] == c["selection"] != b["selection"] == d["selection"]
    assert a["initialization"] == b["initialization"] == "positive-zero"
    assert c["initialization"] == d["initialization"] == "stock"
    for p in [b, c, d]:
        assert all(
            a[k] == p[k] for k in a if k not in {"arm", "initialization", "selection"}
        )
    with pytest.raises(ValueError):
        t.plan("a")


def test_refuse_drift(monkeypatch):
    ids = torch.arange(t.SIZE) * t.MATRIX * 72 // t.SIZE
    monkeypatch.setattr(t.fixed, "mask", lambda folder: ids)
    for arm in t.ARMS:
        with pytest.raises(ValueError, match="mask drift"):
            t.mask(arm)


def test_cross_arm_checkpoint():
    ids = t.sample(COUNTS)
    state = {
        "version": 1,
        "spec": t.base.editor_spec(ids),
        "records": {
            k: {
                "step": torch.tensor(1024.0),
                **{f: torch.ones(shape) for f in t.old.FIELDS},
            }
            for k, shape in t.layout(ids).items()
        },
    }
    parts = []
    for part in t.pack(state, t.plan("b"), [0.25] * 1024, ids):
        f = io.BytesIO()
        torch.save(part, f)
        parts.append(f.getvalue())
    restored, _ = t.restore(parts, t.plan("b"), 1024, ids)
    assert t.value_sha(restored) == t.value_sha(state)
    with pytest.raises(ValueError, match="metadata"):
        t.restore(parts, t.plan("d"), 1024, ids)
