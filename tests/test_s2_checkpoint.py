"""Offline S2 checkpoint contracts; no model updates, corpus, accelerator or storage service."""

import io
import json

import pytest

torch = pytest.importorskip("torch")
import itertools

from trashpanda.cognition import s2_checkpoint as cp

pytestmark = pytest.mark.unit


class Stub:
    def __init__(self):
        self.value = 0

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, state, **kw):
        self.value = state["value"]

    def get_scale(self):
        return 1024


def test_cadence_and_fork():
    saves = [i for i in range(6101) if cp.due(i)]
    assert saves[:5] == [0, 250, 500, 610, 860]
    assert saves[-1] == 6100
    assert max(b - a for a, b in itertools.pairwise(saves)) == 250
    base = cp.Run("reader", "en", 11, "fresh", 610)
    fresh = cp.Run("reader", "en", 11, "fresh", 6100)
    repeat = cp.Run("reader", "en", 11, "repeat", 6100)
    assert fresh.metadata(610) == base.metadata(610) == repeat.metadata(610)
    assert repeat.metadata(860) != fresh.metadata(860)
    assert repeat.offset(610) == 0 and fresh.offset(610) == 9_994_240
    with pytest.raises(ValueError):
        repeat.metadata(500)
    with pytest.raises(ValueError):
        cp.Run("reader", "en", 11, "repeat", 610)
    with pytest.raises(ValueError):
        cp.Run("reader", "en", 11, "fresh", 61000)


def test_manifest_binding(tmp_path, monkeypatch):
    pins = []
    for folder, split, raw in [
        ("small", "train", b"abc"),
        ("small", "valid", b"xyz"),
        ("large", "train", b"abcdef"),
    ]:
        dest = tmp_path / folder
        dest.mkdir(exist_ok=True)
        info = {}
        for ext in ("bin", "ends"):
            path = dest / f"en.{split}.{ext}"
            path.write_bytes(raw)
            info[ext + "_sha256"] = cp.sha(path)
        path = dest / f"en.{split}.json"
        path.write_text(json.dumps(info))
        pins.append(cp.sha(path))
    monkeypatch.setitem(cp.PINS, "en", tuple(pins))
    run = cp.Run("reader", "en", 11, "fresh", 6100)
    run.inputs(tmp_path / "small", tmp_path / "large")
    (tmp_path / "large/en.train.ends").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="boundaries"):
        run.inputs(tmp_path / "small", tmp_path / "large")
    (tmp_path / "small/en.train.json").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="manifest"):
        run.inputs(tmp_path / "small", tmp_path / "large")


@pytest.fixture
def params(tmp_path, monkeypatch):
    monkeypatch.setattr(cp.Run, "inputs", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    return {
        "small": tmp_path,
        "model": Stub(),
        "optimizer": Stub(),
        "scheduler": Stub(),
        "scaler": Stub(),
    }


def test_state_contract_and_branch_isolation(tmp_path, params):
    run = cp.Run("writer", "es", 23, "fresh", 610)
    saved = {}

    def publish(key, step, path, pin):
        assert key == run.key and pin == cp.sha(path)
        saved[step] = (path, step, pin)
        return pin

    def update(step, offset):
        assert offset == step * cp.UPDATE
        for obj in params.values():
            if isinstance(obj, Stub):
                obj.value += 1
        return 1.0

    assert (
        cp.run_updates(run, tmp_path, update=update, publish=publish, **params) == 610
    )
    assert list(saved) == [0, 250, 500, 610]
    path, step, pin = saved[610]
    states = [Stub() for _ in range(4)]
    for arm in ("repeat", "fresh"):
        cp.restore(cp.Run("writer", "es", 23, arm, 6100), path, step, pin, *states)
        assert [x.value for x in states] == [610] * 4
    for wrong in [("reader", "es", 23), ("writer", "en", 23), ("writer", "es", 47)]:
        with pytest.raises(ValueError, match="trajectory"):
            cp.restore(cp.Run(*wrong, "fresh", 610), path, step, pin, *states)
    with pytest.raises(ValueError, match="digest"):
        cp.restore(run, path, step, "0" * 64, *states)
    with pytest.raises(ValueError, match="trajectory"):
        cp.restore(run, path, 500, pin, *states)
    with pytest.raises(FileExistsError):
        cp.run_updates(run, tmp_path, update=update, publish=publish, **params)


def test_missing_ack_stops_before_next_update(tmp_path, params):
    run = cp.Run("reader", "en", 11, "fresh", 610)
    with pytest.raises(RuntimeError, match="acknowledged"):
        cp.run_updates(
            run,
            tmp_path,
            update=lambda *_: pytest.fail("advanced"),
            publish=lambda *_: None,
            **params,
        )
    assert cp.checkpoint_path(tmp_path / run.key, 0).is_file()


def test_frame(tmp_path):
    path = tmp_path / "fixture"
    path.write_bytes(b"test")
    digest = cp.sha(path)
    output = io.BytesIO()
    send = cp.stream_publisher(output, io.BytesIO((digest + "\n").encode()))
    assert send("reader-en-11-fresh", 250, path, digest) == digest
    line, data = output.getvalue().split(b"\n", 1)
    assert json.loads(line)["size"] == len(data) == 4
    with pytest.raises(RuntimeError):
        send("reader-en-11-fresh", 250, path, digest)
