import io
import json

import pytest

torch = pytest.importorskip("torch")
from scripts import ms8_train56 as t


def test_input_gate(monkeypatch, tmp_path):
    row = {
        "id": "one",
        "user": "repair",
        "assistant": "fixed",
        "tests": ["private assertion"],
    }
    data = json.dumps(row).encode()
    meta = json.dumps(
        {"verification": "verified", "train": {"rows": 1, "sha256": t.sha(data)}}
    ).encode()
    (tmp_path / "train.jsonl").write_bytes(data)
    (tmp_path / "manifest.json").write_bytes(meta)
    monkeypatch.setattr(t, "COUNT", 1)
    monkeypatch.setattr(t, "TRAIN_SHA", t.sha(data))
    monkeypatch.setattr(t, "MANIFEST_SHA", t.sha(meta))
    assert t.pairs(tmp_path) == [("repair", "fixed")]
    (tmp_path / "train.jsonl").write_bytes(data + b"\n")
    with pytest.raises(ValueError, match="dataset pin"):
        t.pairs(tmp_path)


def save(x):
    f = io.BytesIO()
    torch.save(x, f)
    return f.getvalue()


def test_final_boundary():
    assert 10000 < t.COUNT == t.BOUNDARIES[-1] and len(set(t.BOUNDARIES)) == len(
        t.BOUNDARIES
    )
    assert t.BOUNDARIES[:-1] == tuple(range(1024, t.COUNT, 1024))
    spec = t.plan()
    assert (
        spec["coordinates"] == 2903040
        and spec["selection"]
        == "ff64b354270c03cb5ebdc70ac3e772020837b76f885249da0ed43cc8eb93b567"
    )
    state = {
        "version": 1,
        "spec": (t.old.small.REV, t.old.pilot.SHAPE, t.LR, 0.01),
        "records": {},
    }
    for i, (k, shape) in enumerate(t.old.shapes("refined").items()):
        state["records"][k] = {
            "step": torch.tensor(float(t.COUNT)),
            **{
                field: torch.full(shape, float(i + j + 1))
                for j, field in enumerate(t.old.FIELDS)
            },
        }
    history = [i / 701 for i in range(t.COUNT)]
    parts = list(map(save, t.pack(state, spec, history)))
    assert len(parts) == 4 and max(map(len, parts)) < 10 * 2**20
    restored, losses = t.restore(parts, spec, t.COUNT)
    assert losses == history and t.fingerprint(state) == t.fingerprint(restored)
    with pytest.raises(ValueError, match="incomplete"):
        t.restore(parts[:-1], spec, t.COUNT)
    with pytest.raises(ValueError, match="metadata"):
        t.restore(parts[::-1], spec, t.COUNT)
    with pytest.raises(ValueError, match="metadata"):
        t.restore(parts, spec, 1024)
    obj = torch.load(io.BytesIO(parts[0]), weights_only=True)
    obj["losses"][0] = 123
    with pytest.raises(ValueError, match="history"):
        t.restore([save(obj), *parts[1:]], spec, t.COUNT)
