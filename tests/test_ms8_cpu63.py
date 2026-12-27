import json

import pytest

from scripts import ms8_cpu63 as c


def test_edit_is_fp32_and_not_in_place():
    torch = pytest.importorskip("torch")
    w = torch.ones(3, 4, dtype=torch.bfloat16)
    value = torch.tensor([0.00003019, 1.00012])
    ids = torch.tensor([1, 11])
    x = torch.eye(4)
    expected = w.float()
    expected.view(-1)[ids] = value
    assert torch.equal(c.project(x, w, None, (ids, value)), expected.T)
    assert torch.equal(c.project(x, w, None, None), torch.ones(4, 3))


def test_incomplete():
    with pytest.raises(ValueError, match="incomplete"):
        c.grade("scalar", b"")


def test_trace(monkeypatch):
    header = {
        "arm": "scalar",
        "state": c.STATE,
        "inputs": c.PROMPTS,
        "torch": "2.15.0+cpu",
        "transformers": "5.27.0",
    }
    rows = [{"text": "", "tokens": [151645]} for _ in range(24)]

    def stream():
        return "\n".join(map(json.dumps, [header, *rows, {"seconds": 3.0}])).encode()

    assert len(c.grade("scalar", stream())["repairs"]) == 24
    with pytest.raises(ValueError, match="header"):
        c.grade("stock", stream())
    monkeypatch.setattr(
        c.panel.repairs,
        "grade",
        lambda texts: [{"public": "unstable", "full": "not_run"} for _ in texts],
    )
    with pytest.raises(ValueError, match="unstable"):
        c.grade("scalar", stream())
    rows[-1]["tokens"] = [0]
    with pytest.raises(ValueError, match="tokens"):
        c.grade("scalar", stream())
