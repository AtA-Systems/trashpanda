import io
import math

import pytest

torch = pytest.importorskip("torch")
from scripts import ms8_train55 as train


def test_data_and_controls():
    items = train.pairs()
    assert len(items) == 256 and items == train.pairs()
    assert (
        train.plan("refined")["order"]
        == "8e25e87b9a1be4612c5b0ff8fdb351e2907f89f0f7e8670ef87ea4e345b0f7fc"
    )
    assert len({r[0] for r in train.lessons()}) == 160
    assert not set(items).intersection(
        p for v in train.s.panels()[1].values() for p in v
    )
    for a, b in [("target", "random"), ("refined", "matched")]:
        x, y = train.indices(a), train.indices(b)
        assert x.keys() == y.keys() and sum(map(len, x.values())) == 1080
        for i in x:
            assert len(x[i]) == len(y[i]) and not set(x[i]) & set(y[i])
    assert len(train.indices("refined")) == 22
    with pytest.raises(ValueError):
        train.indices("bad")


def saved(x):
    f = io.BytesIO()
    torch.save(x, f)
    return f.getvalue()


@pytest.mark.parametrize("arm", train.ARMS)
def test_shards(arm):
    spec = train.plan(arm)
    layout = train.shapes(arm)
    assert sum(math.prod(shape) for shape in layout.values()) == train.SIZE
    records = {
        k: {
            "step": torch.tensor(64.0),
            **{
                field: torch.full(shape, float(i + 1 + j))
                for j, field in enumerate(train.FIELDS)
            },
        }
        for i, (k, shape) in enumerate(layout.items())
    }
    state = {
        "version": 1,
        "spec": (train.small.REV, train.pilot.SHAPE, train.pilot.LR, 0.01),
        "records": records,
    }
    losses = list(range(64))
    data = list(map(saved, train.pack(state, spec, losses)))
    assert len(data) == 4 and max(map(len, data)) < 10 * 2**20
    restored, history = train.unpack(data, spec, 64)
    assert history == losses and train.pilot.fingerprint(
        state
    ) == train.pilot.fingerprint(restored)
    with pytest.raises(ValueError, match="incomplete"):
        train.unpack(data[:-1], spec, 64)
    with pytest.raises(ValueError, match="metadata"):
        train.unpack(data[::-1], spec, 64)
    with pytest.raises(ValueError, match="metadata"):
        train.unpack(data, spec, 256)
    with pytest.raises(ValueError, match="metadata"):
        train.unpack(data, {**spec, "lr": 1}, 64)
    part = torch.load(io.BytesIO(data[0]), weights_only=True)
    part["tensor"][0] = float("nan")
    with pytest.raises(ValueError, match="shard"):
        train.unpack([saved(part), *data[1:]], spec, 64)
