"""Offline cumulative mask checks; no model downloads."""

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from scripts import ms8_search59 as s


def toy():
    model = torch.nn.Module()
    model.layer = torch.nn.Module()
    model.layer.mlp = torch.nn.Module()
    model.layer.mlp.gate_proj = torch.nn.Linear(8, 1, bias=False)
    w = model.layer.mlp.gate_proj.weight
    with torch.no_grad():
        w.fill_(1)
    return s.Pruner(model), w[0]


def test_binary_avoid_damage():
    p, w = toy()
    replay = SimpleNamespace(check=lambda: (True, 120) if w[2] else (False, 4))
    delta, v, cursor, _, log = s.search_window(
        p, replay, torch.arange(8), 8, float("inf")
    )
    assert delta.tolist() == [0, 1, 3, 4, 5, 6, 7] and cursor == 8
    assert w.tolist() == [0, 0, 1, 0, 0, 0, 0, 0]
    assert log[0] == [8, 4, False]
    p.restore(delta, v)
    assert w.tolist() == [1] * 8


def test_partial_screen_undo():
    p, w = toy()
    with pytest.raises(ValueError, match="partial"):
        s.search_window(
            p,
            SimpleNamespace(check=lambda: (True, 4)),
            torch.arange(8),
            8,
            float("inf"),
        )
    assert w.tolist() == [1] * 8


def test_confirm_prior_survives():
    p, w = toy()
    ids = torch.tensor([1])
    old = p.zero(ids)
    delta = torch.tensor([3, 5])
    v = p.zero(delta)
    a, b, status = s.confirm(p, ids, old, delta, v, [[1]], lambda: [[2]])
    assert status == "rollback" and w.tolist() == [1, 0, 1, 1, 1, 1, 1, 1]
    a, b, status = s.confirm(p, a, b, delta, p.zero(delta), [[1]], lambda: [[1]])
    assert status == "verified" and a.tolist() == [1, 3, 5]
    p.restore(a, b)
    assert w.tolist() == [1] * 8


def test_mask():
    ids = torch.tensor([31, 32, 5, 0, 127])
    chunks = s.parts(ids, 128)
    assert torch.equal(s.unpack(chunks, 128), ids.sort().values)
    with pytest.raises(ValueError):
        s.unpack([chunks[0] + b"x", *chunks[1:]], 128)
    with pytest.raises(ValueError):
        s.parts(torch.tensor([1, 1]), 128)
    with pytest.raises(ValueError):
        s.parts(torch.tensor([128]), 128)


def test_verify(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "reference", lambda: ([], [[1]]))
    monkeypatch.setattr(s, "SIZE", 128)
    real = s.unpack
    monkeypatch.setattr(s, "unpack", lambda chunks: real(chunks, 128))
    result = {"plan": s.plan(), "records": {}}
    for step in [1, 2]:
        folder = tmp_path / str(step)
        folder.mkdir()
        blobs = s.parts(torch.arange(step), 128)
        for i, blob in enumerate(blobs):
            (folder / f"part{i}.bin").write_bytes(blob)
        result["records"][str(step)] = {
            "changed": step,
            "base": s.base.BASE,
            "parts": list(map(s.base.sha, blobs)),
            "consumed": 1,
            "skip": 0,
            "status": "verified",
            "candidate": 1,
            "trials": [[1, 120, True]],
            "generated_sha": s.base.sha(s.base.encode([[1]])),
        }
    path = tmp_path / "result.json"
    path.write_text(json.dumps(result))
    assert s.verify(tmp_path) == result
    result["records"]["2"]["generated_sha"] = "wrong"
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="greedy"):
        s.verify(tmp_path)
