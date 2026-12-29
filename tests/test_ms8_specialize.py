import pytest

torch = pytest.importorskip("torch")
from scripts.ms8_specialize import (
    CAL,
    LIMIT,
    PROBE,
    choose,
    digest,
    encode,
    order,
    restore,
)

pytestmark = pytest.mark.unit


def test_partition_and_contrast():
    assert sorted(order()) == list(range(64))
    assert order() == order(42) != order(43)
    assert not {q for q, _ in PROBE} & {q for q, _ in CAL}
    code = torch.tensor([[100.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    other = torch.tensor([[0.0, 0.0, 10.0]])
    assert choose(code, other, 2) == [0, 2]
    with pytest.raises(ValueError):
        choose(code, other * 0, 1)


def test_snapshot_roundtrip_and_identity(tmp_path):
    spec = {"arm": "target", "steps": 16, "lr": 0.0005}
    p = torch.nn.Parameter(torch.zeros(37, 5120 * 3))
    opt = torch.optim.AdamW([p], lr=spec["lr"], foreach=False)
    for _ in range(8):
        p.grad = torch.ones_like(p)
        opt.step()
    s = {
        "plan": spec,
        "step": 8,
        "loss": [1.0] * 8,
        "indices": list(range(37)),
        "train": {"tensor": p.detach()},
        "optimizer": opt.state_dict(),
    }
    b = encode(s)
    assert len(b) < LIMIT
    path = tmp_path / "state.pt"
    path.write_bytes(b)
    assert torch.equal(restore(path, digest(b), spec)["train"]["tensor"], p)
    with pytest.raises(ValueError, match="digest"):
        restore(path, "bad", spec)
    with pytest.raises(ValueError, match="identity"):
        restore(path, digest(b), dict(spec, arm="random"))
    s["optimizer"]["state"][0]["exp_avg"][0, 0] = float("nan")
    path.write_bytes(encode(s))
    with pytest.raises(ValueError, match="tensors"):
        restore(path, digest(path.read_bytes()), spec)
