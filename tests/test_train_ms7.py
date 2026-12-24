import numpy as np
import pytest
import torch

from scripts import train_ms7 as t

pytestmark = pytest.mark.unit


def test_schedule_and_batch(tmp_path):
    path = tmp_path / "test.npz"
    n = 64
    q = np.zeros((n, 42), dtype=np.int32)
    q[:, :3] = [101, 12, 102]
    docs = np.zeros((5, 214), dtype=np.int32)
    docs[:, :3] = [80, 90, 102]
    docs[1, 3:] = 17
    r = np.broadcast_to(np.arange(5, dtype=np.int32), (n, 4, 5))
    x = np.zeros((*r.shape, 16), dtype=np.float32)
    y = np.zeros((n, 4), dtype=np.int64)
    np.savez(path, q=q, docs=docs, refs=r, x=x, y=y)
    d = t.Data(path, "cpu")
    seen = set()
    for group, (idx, v, w, tokens) in enumerate(t.schedule(d, 11, 0)):
        assert len(idx) == 4
        for j in range(4):
            k = 1 if group == 0 else 5
            args, _ = d.batch(
                torch.from_numpy(idx[j]), torch.from_numpy(v[j]), k, int(w[j])
            )
            ids, types, _ = args
            assert ids[0, 0, :7].tolist() == [101, 12, 102, 80, 90, 102, 0]
            assert types[0, 0, :4].tolist() == [0, 0, 0, 1]
            assert ids.count_nonzero().item() == tokens[j]
            seen.update(zip(idx[j], v[j], strict=True))
    assert len(seen) == 4 * n
    assert t.evaluate(t.WikiCore(), d, [0])["n"] == 1


def test_rates():
    assert t.lr_factor(1000) == 1 and t.lr_factor(20000) == 0
    model = t.WikiCore()
    for flag in [True, False]:
        opt = t.optimizer(model, flag, False)
        assert [g["peak"] for g in opt.param_groups] == [2e-5 if flag else 3e-4, 3e-4]


def test_sdk_roundtrip(tmp_path):
    lane = object.__new__(t.Fit)
    lane.name = "scratch11"
    lane.seed = 11
    lane.root = tmp_path
    lane.model = t.WikiCore()
    lane.opt = t.optimizer(lane.model, False, False)
    lane.identity = "demo"
    lane.ranker = {}
    lane.tokens = 10
    lane.scaler = torch.amp.GradScaler("cpu", init_scale=32)
    lane.best = 10
    lane.best_step = 1
    lane.loss = lane.model.project.weight.sum()
    lane.scaler.scale(lane.loss).backward()
    lane.scaler.step(lane.opt)
    lane.scaler.update()
    lane.check(1)
    path = lane.save(1)
    p = t.cp.load_checkpoint(path, model=lane.model, optimizer=lane.opt)
    assert (
        p["state"]["update_step"] == 1
        and p["sampler"]["next_step"] == 2
        and p["extra"]["best"] == 10
    )
